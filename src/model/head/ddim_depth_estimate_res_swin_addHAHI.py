# Copyright (c) OpenMMLab. All rights reserved.
import copy
import torch
from torch import nn
import torch.nn.functional as F
from mmdet3d.models.builder import HEADS, build_loss
from mmcv.runner import BaseModule, ModuleList, force_fp32
from mmcv.cnn import ConvModule, build_conv_layer, build_norm_layer, build_upsample_layer
from model.diffusers.schedulers.scheduling_ddim import DDIMScheduler
from typing import Union, Dict, Tuple, Optional
from .mmbev_base_depth_refine import BaseDepthRefine
from model.ops.depth_transform import DEPTH_TRANSFORM
from model.necks.hahi import HAHIHeteroNeck


class _ResBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, skip=None):
        if skip is None:
            skip = x
        return self.relu(self.block(x) + skip)


@HEADS.register_module()
class DDIMDepthEstimate_Swin_ADDHAHI(BaseDepthRefine):

    def __init__(
            self,
            up_scale_factor=1,
            inference_steps=20,
            num_train_timesteps=1000,
            return_indices=None,
            fusion_mode=1,
            skip_source='pred',
            dual_stream=False,
            phys_space_fusion=False,
            depth_transform_cfg=dict(type='DeepDepthTransformWithUpsampling', hidden=16, eps=1e-6),
            **kwargs
    ):
        super().__init__(blur_depth_head=False, **kwargs)
        self.fusion_mode       = fusion_mode
        self.skip_source       = skip_source
        self.dual_stream       = dual_stream
        self.phys_space_fusion = phys_space_fusion
        # channels_in = kwargs['in_channels'][0] + self.depth_embed_dim
        fpn_dim = 256
        channels_in = fpn_dim
        # print('channels_in numbers are {}'.format(channels_in))
        in_channels=[192, 384, 768, 1536]
        """
        for siwn large
        torch.Size([1, 192, 57, 76])
        torch.Size([1, 384, 29, 38])
        torch.Size([1, 768, 15, 19])
        torch.Size([1, 1536, 8, 10])
        """
        if up_scale_factor == 1:
            self.up_scale = nn.Identity()
        else:
            self.up_scale = lambda tensor: F.interpolate(tensor, scale_factor=up_scale_factor, mode='bilinear')
        self.depth_transform = DEPTH_TRANSFORM.build(depth_transform_cfg)
        self.return_indices = return_indices
        self.model = ScheduledCNNRefine(channels_in=channels_in, channels_noise=kwargs['depth_feature_dim'], )
        self.diffusion_inference_steps = inference_steps
        self.scheduler = DDIMScheduler(num_train_timesteps=num_train_timesteps, clip_sample=False)
        self.pipeline = CNNDDIMPipiline(self.model, self.scheduler)
        del self.weight_head
        del self.conv_lateral
        del self.conv_up
        upsample_cfg=dict(type='deconv', bias=False)
        self.hahineck = HAHIHeteroNeck(in_channels=[192, 384, 768, 1536], out_channels=[192, 384, 768, 1536],
                                    embedding_dim=512, positional_encoding=dict(type='SinePositionalEncoding', num_feats=256),
                                    scales=[1, 1, 1, 1], cross_att=False, self_att=False, num_points=8)
        self.conv_lateral = ModuleList()
        self.conv_up = ModuleList()
        for i in range(len(in_channels)):
            self.conv_lateral.append(
                nn.Sequential(
                    nn.Conv2d(in_channels[i], fpn_dim, 3, 1, 1, bias=False),
                    build_norm_layer(dict(type='BN'), fpn_dim)[1],
                    nn.ReLU(True),
                    #     nn.Conv2d(depth_embed_dim, depth_embed_dim, 3, 1, 1, bias=False),
                    #     build_norm_layer(norm_cfg, depth_embed_dim)[1],
                    #     nn.ReLU(True),
                )
            )

            if i != 0:
                self.conv_up.append(
                    nn.Sequential(
                        build_upsample_layer(
                            upsample_cfg,
                            in_channels=fpn_dim,
                            out_channels=fpn_dim,
                            kernel_size=2,
                            stride=2,
                        ),
                        build_norm_layer(dict(type='BN'), fpn_dim)[1],
                        nn.ReLU(True),
                    )
                )

        # ========== 融合网络模块 ==========
        self.pred_proj = nn.Conv2d(1, 64, kernel_size=1, bias=False)

        if dual_stream:
            self.stream_pred = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )
            self.stream_lr = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )
            stem_in = 64
        else:
            self.stream_pred = None
            self.stream_lr   = None
            stem_in = 2

        self.fusion_stem = nn.Sequential(
            nn.Conv2d(stem_in, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.res1 = _ResBlock(64)
        self.res2 = _ResBlock(64)
        self.res3 = _ResBlock(64)
        self.fusion_out = nn.Conv2d(64, 1, kernel_size=3, stride=1, padding=1)


    def forward(self, fp, depth_map, depth_mask, gt_depth_map=None, return_loss=False, **kwargs):
        """
        fp: List[Tensor]
        depth_map: Tensor with shape bs, 1, h, w
        depth_mask: Tensor with shape bs, 1, h, w
        """
        if self.detach_fp is not False and self.detach_fp is not None:
            if isinstance(self.detach_fp, (list, tuple, range)):
                fp = [it for it in fp]
                for i in self.detach_fp:
                    fp[i] = fp[i].detach()
            else:
                fp = [it.detach() for it in fp]

        # depth_map_t = self.depth_transform.t(depth_map)
        gt_map_t = self.depth_transform.t(gt_depth_map)
        # down scale to latent
        # 多层感知机/人为设定 很多通道怎么 变成深度值
        # latent_depth_mask = nn.functional.adaptive_max_pool2d(depth_mask.float(), output_size=depth_map_t.shape[-2:])
        # depth = torch.cat((depth_map_t, latent_depth_mask), dim=1)  # bs, 2, h, w if traditional bs, 1+dim, h, w if deep
        # 模型里面隐形编码了mask 哪些是真值
        # for f in fp:
        #     print(f.shape)
        fp = self.hahineck(fp)

        for i in range(len(fp)):
            f = fp[len(fp) - i - 1]
            x = self.conv_lateral[len(fp) - i - 1](f)
            # conv_lateral 只是通道转换
            # x = torch.cat((f, depth_embed), axis=1)
            # x = f
            # print('current x {}'.format(x.shape))
            if i > 0:
                # print('current pre_x {}'.format(pre_x.shape)) # in case some odd numbers, nyudepth shape is fixed
                x = x + nn.functional.adaptive_avg_pool2d(self.conv_up[len(fp) - i - 1](pre_x), output_size=x.shape[-2:])
            pre_x = x

            # 和ddim random feature map是一样的尺寸 （长宽一样，通道数不一定）
            # x 是condition，没有参与真值回归
        # x = self.convup_fp(x)
        # print('x after fpn {}'.format(x))
        # upscale x into depth real size will crush the me
        # x = self.
        refined_depth_t, = self.pipeline(
            batch_size=x.shape[0],
            device=x.device,
            dtype=x.dtype,
            shape=gt_map_t.shape[-3:],
            # shape=x.shape[-3:],
            input_args=(
                x,
                None,
                None,
                None
            ),
            num_inference_steps=self.diffusion_inference_steps,
            return_dict=False,
        )
        # print('final_latent_output {}'.format(refined_depth_t.shape))
        refined_depth = self.depth_transform.inv_t(refined_depth_t)

        # ========== 方案B：输出层融合 ==========
        low_dem = kwargs.get('low_dem', None)

        if low_dem is not None:
            if self.phys_space_fusion:
                norm_params = kwargs.get('norm_params', None)
                assert norm_params is not None
                B = refined_depth.shape[0]
                lr_min   = torch.tensor([p['cop_10m_min']   for p in norm_params],
                                        dtype=torch.float32).view(B,1,1,1).to(refined_depth.device)
                lr_range = torch.tensor([p['cop_10m_range'] for p in norm_params],
                                        dtype=torch.float32).view(B,1,1,1).to(refined_depth.device)
                pred_in = refined_depth * lr_range + lr_min
                lr_in   = low_dem * lr_range + lr_min
            else:
                pred_in = refined_depth
                lr_in   = low_dem

            if self.dual_stream:
                fused = torch.cat([self.stream_pred(pred_in), self.stream_lr(lr_in)], dim=1)
            else:
                fused = torch.cat([pred_in, lr_in], dim=1)
            x0 = self.fusion_stem(fused)

            if self.skip_source == 'residual':
                skip_input = refined_depth - low_dem
            else:
                skip_input = refined_depth

            if self.fusion_mode == 1:
                pred_64 = self.pred_proj(skip_input)
                x1 = self.res1(x0, skip=pred_64)
                x2 = self.res2(x1)
                x3 = self.res3(x2)
                pred_final_raw = self.fusion_out(x3)
            elif self.fusion_mode == 2:
                pred_64 = self.pred_proj(skip_input)
                x1 = self.res1(x0, skip=pred_64)
                x2 = self.res2(x1, skip=pred_64)
                x3 = self.res3(x2, skip=pred_64)
                pred_final_raw = self.fusion_out(x3)
            else:
                x1 = self.res1(x0)
                x2 = self.res2(x1)
                x3 = self.res3(x2)
                if self.phys_space_fusion:
                    pred_final_raw = self.fusion_out(x3)
                else:
                    pred_final_raw = self.fusion_out(x3) + pred_in

            if self.phys_space_fusion:
                pred_final = refined_depth + pred_final_raw
            else:
                pred_final = pred_final_raw
                #pred_final = torch.sigmoid(pred_final_raw)
        else:
            pred_final = refined_depth

        ddim_loss = self.ddim_loss_gt(
                pred_depth=pred_final,
                gt_depth=gt_map_t,
                refine_module_inputs=(x, None, None, None),
                blur_depth_t=gt_map_t,
                weight=1.0)

        output = {'pred': pred_final, 'pred_init': gt_map_t, 'blur_depth_t': gt_map_t,
                'ddim_loss': ddim_loss, 'gt_map_t': gt_map_t,
                'pred_latent': torch.tanh(refined_depth_t),
                'pred_uncertainty': None,
                'pred_inter': None, 'weight_map': None,
                'guidance': None, 'offset': None, 'aff': None,
                'gamma': None, 'confidence': None}

        return output

    def loss(self, pred_depth, gt_depth, refine_module_inputs, blur_depth_t, pred_uncertainty=None, weight_map=None,
             **kwargs):
        loss_dict = super().loss(pred_depth, gt_depth, pred_uncertainty, weight_map, **kwargs)
        for loss_cfg in self.loss_cfgs:
            loss_fnc_name = loss_cfg['loss_func']
            loss_key = loss_cfg['name']
            if loss_key == 'ddim_loss':
                loss_fnc = self.ddim_loss
            else:
                continue
            loss = loss_fnc(
                pred_depth=pred_depth, pred_uncertainty=pred_uncertainty,
                gt_depth=gt_depth,
                refine_module_inputs=refine_module_inputs,
                blur_depth_t=blur_depth_t,
                weight_map=weight_map, **loss_cfg, **kwargs
            )
            loss_dict[loss_key] = loss
        return loss_dict

    def ddim_loss(self, gt_depth, refine_module_inputs, blur_depth_t, weight, **kwargs):
        # Sample noise to add to the images
        noise = torch.randn(blur_depth_t.shape).to(blur_depth_t.device)
        bs = blur_depth_t.shape[0]

        # Sample a random timestep for each image
        timesteps = torch.randint(0, self.scheduler.num_train_timesteps, (bs,), device=gt_depth.device).long()
        # 这里的随机是在 bs维度，这个情况不能太小。
        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_images = self.scheduler.add_noise(blur_depth_t, noise, timesteps)

        noise_pred = self.model(noisy_images, timesteps, *refine_module_inputs)

        # 计算DDIM损失（与L1/L2保持一致：Sum of means）
        # 先对每个样本的空间和通道维度求MSE平均
        loss_per_sample = F.mse_loss(noise_pred, noise, reduction='none')  # (B, 16, 90, 90)
        loss_per_sample = loss_per_sample.mean(dim=[1, 2, 3])  # (B,) - 每个样本的平均MSE
        # 再对batch求和（与L1/L2一致，避免在main.py中双重平均）
        loss = loss_per_sample.sum()  # 标量 - Sum of means

        return loss

    def ddim_loss_gt(self, gt_depth, refine_module_inputs, blur_depth_t, weight, **kwargs):
        # Sample noise to add to the images
        noise = torch.randn(gt_depth.shape).to(gt_depth.device)
        bs = gt_depth.shape[0]

        # Sample a random timestep for each image
        timesteps = torch.randint(0, self.scheduler.num_train_timesteps, (bs,), device=gt_depth.device).long()
        # 这里的随机是在 bs维度，这个情况不能太小。
        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_images = self.scheduler.add_noise(gt_depth, noise, timesteps)

        noise_pred = self.model(noisy_images, timesteps, *refine_module_inputs)

        # 计算DDIM损失（与L1/L2保持一致：Sum of means）
        # 先对每个样本的空间和通道维度求MSE平均
        loss_per_sample = F.mse_loss(noise_pred, noise, reduction='none')  # (B, 16, 90, 90)
        loss_per_sample = loss_per_sample.mean(dim=[1, 2, 3])  # (B,) - 每个样本的平均MSE
        # 再对batch求和（与L1/L2一致，避免在main.py中双重平均）
        loss = loss_per_sample.sum()  # 标量 - Sum of means

        return loss


class CNNDDIMPipiline:
    '''
    Modified from https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/ddim/pipeline_ddim.py
    '''

    def __init__(self, model, scheduler):
        super().__init__()
        self.model = model
        self.scheduler = scheduler

    def __call__(
            self,
            batch_size,
            device,
            dtype,
            shape,
            input_args,
            generator: Optional[torch.Generator] = None,
            eta: float = 0.0,
            num_inference_steps: int = 50,
            return_dict: bool = True,
            **kwargs,
    ) -> Union[Dict, Tuple]:
        if generator is not None and generator.device.type != self.device.type and self.device.type != "mps":
            message = (
                f"The `generator` device is `{generator.device}` and does not match the pipeline "
                f"device `{self.device}`, so the `generator` will be ignored. "
                f'Please use `generator=torch.Generator(device="{self.device}")` instead.'
            )
            raise RuntimeError(
                "generator.device == 'cpu'",
                "0.11.0",
                message,
            )
            generator = None

        # Sample gaussian noise to begin loop
        image_shape = (batch_size, *shape)

        image = torch.randn(image_shape, generator=generator, device=device, dtype=dtype)
        # print('random_noise is {}'.format(image.shape))
        # set step values
        self.scheduler.set_timesteps(num_inference_steps)

        for t in self.scheduler.timesteps:
            # timesteps 选择了20步
            # 1. predict noise model_output
            model_output = self.model(image, t.to(device), *input_args)

            # 2. predict previous mean of image x_t-1 and add variance depending on eta
            # eta corresponds to η in paper and should be between [0, 1]
            # do x_t -> x_t-1
            image = self.scheduler.step(
                model_output, t, image, eta=eta, use_clipped_model_output=True, generator=generator
            )['prev_sample']

        if not return_dict:
            return (image,)

        return {'images': image}


class UpSample(nn.Sequential):
    '''Fusion module
    From Adabins

    '''
    def __init__(self, skip_input, output_features, conv_cfg=None, norm_cfg=None, act_cfg=None):
        super(UpSample, self).__init__()
        self.convA = ConvModule(skip_input, output_features, kernel_size=3, stride=1, padding=1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.convB = ConvModule(output_features, output_features, kernel_size=3, stride=1, padding=1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)

    def forward(self, x, concat_with):
        up_x = F.interpolate(x, size=[concat_with.size(2), concat_with.size(3)], mode='bilinear', align_corners=True)
        return self.convB(self.convA(torch.cat([up_x, concat_with], dim=1)))


class UpSample_add(nn.Sequential):
    '''Fusion module
    From Adabins

    '''
    def __init__(self, skip_input, output_features, conv_cfg=None, norm_cfg=None, act_cfg=None):
        super(UpSample_add, self).__init__()
        self.convA = ConvModule(skip_input, output_features, kernel_size=3, stride=1, padding=1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.convB = ConvModule(output_features, output_features, kernel_size=3, stride=1, padding=1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)

    def forward(self, x, concat_with):
        up_x = F.interpolate(x, size=[concat_with.size(2), concat_with.size(3)], mode='bilinear', align_corners=True)
        return self.convB(self.convA(up_x + concat_with))


class ScheduledCNNRefine(BaseModule):
    def __init__(self, channels_in, channels_noise, **kwargs):
        super().__init__(**kwargs)
        self.noise_embedding = nn.Sequential(
            nn.Conv2d(channels_noise, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, 64),
            # 不能用batch norm，会统计输入方差，方差会不停的变
            nn.ReLU(True),
            nn.Conv2d(64, channels_in, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, channels_in),
            nn.ReLU(True),
        )
        self.upsample_fuse = UpSample_add(channels_in, channels_in)

        self.time_embedding = nn.Embedding(1280, channels_in)

        self.pred = nn.Sequential(
            nn.Conv2d(channels_in, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, 64),
            nn.ReLU(True),
            #nn.LeakyReLU(0.2, True),#和GT保持一致
            nn.Conv2d(64, channels_noise, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, channels_noise),
            #nn.LeakyReLU(0.2, True),#和GT保持一致
            nn.ReLU(True),
        )

    def forward(self, noisy_image, t, *args):
        feat, blur_depth, sparse_depth, sparse_mask = args
        # print('debug: feat shape {}'.format(feat.shape))
        # diff = (noisy_image - blur_depth).abs()
        if t.numel() == 1:
            # print(t)
            feat = feat + self.time_embedding(t)[..., None, None]
            # feat = feat + self.time_embedding(t)[None, :, None, None]
            # t 如果本身是一个值，需要扩充第一个bs维度 (这个暂时不适用)
        else:
            # print(t)
            feat = feat + self.time_embedding(t)[..., None, None]
        # layer(feat) - noise_image
        # blur_depth = self.layer(feat);
        # ret =  a* noisy_image - b * blur_depth
        # print('debug: noisy_image shape {}'.format(noisy_image.shape))
        # feat = feat + self.noise_embedding(noisy_image)
        feat = self.upsample_fuse(feat, self.noise_embedding(noisy_image))

        ret = self.pred(feat)

        return ret
