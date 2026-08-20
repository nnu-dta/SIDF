from . import BaseLoss
import torch


class Diffusion_DCbase_Loss(BaseLoss):
    def __init__(self, args):
        super(Diffusion_DCbase_Loss, self).__init__(args)

        self.loss_name = []

        for k, _ in self.loss_dict.items():
            self.loss_name.append(k)

    def compute(self, sample, output):
        loss_val = []

        for idx, loss_type in enumerate(self.loss_dict):
            loss = self.loss_dict[loss_type]
            loss_func = loss['func']
            if loss_func is None:
                continue

            pred = output['pred']
            gt = sample['gt']

            if loss_type in ['L1', 'L2', 'Sig']:
                loss_tmp = loss_func(pred, gt)
            elif loss_type in ['DDIM']:
                loss_tmp = output['ddim_loss']
            elif loss_type in ['BIN']:
                # loss_bindepth = output['bin_losses']['loss_depth']
                # loss_binhamfer = output['bin_losses']['loss_chamfer']
                loss_tmp = 0
                for key, value in output['bin_losses'].items():
                    loss_tmp = loss_tmp + value
            elif loss_type in ['MFDE']:
                # MFDE损失需要额外的norm_params参数
                norm_params = sample.get('norm_params', None)
                loss_tmp = loss_func(pred, gt, norm_params)
            elif loss_type in ['Slope']:
                # 坡度损失：约束梯度一致性（物理空间计算）
                norm_params = sample.get('norm_params', None)
                loss_tmp = loss_func(pred, gt, norm_params)
            elif loss_type in ['LatentL1']:
                # 潜空间L1损失：约束潜空间表示的一致性
                pred_latent = output.get('pred_latent', None)
                gt_latent = output.get('gt_map_t', None)
                if pred_latent is None or gt_latent is None:
                    raise ValueError("LatentL1Loss requires 'pred_latent' and 'gt_map_t' in output")
                loss_tmp = loss_func(pred_latent, gt_latent)
            else:
                raise NotImplementedError

            loss_tmp = loss['weight'] * loss_tmp
            loss_val.append(loss_tmp)

        loss_val = torch.stack(loss_val)

        loss_sum = torch.sum(loss_val, dim=0, keepdim=True)

        loss_val = torch.cat((loss_val, loss_sum))
        loss_val = torch.unsqueeze(loss_val, dim=0).detach()

        return loss_sum, loss_val
