"""
DiffusionDepth训练日志与可视化模块

主要功能：
1. 记录损失和指标到TensorBoard和文本文件
2. 生成可视化图像（RGB、深度图、预测结果对比）
3. 保存每个epoch的预测结果到磁盘
4. 处理7通道DEM数据的特殊归一化需求（RGB + 4个方向深度图）

数据流：
训练循环 → add() 收集损失/指标 → update() 聚合并记录到TensorBoard → save() 保存可视化结果
"""
from . import BaseSummary
import torch
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image

# 深度图可视化的颜色映射（plasma配色方案：紫-蓝-绿-黄）
cm = plt.get_cmap('plasma')
# cm = plt.get_cmap('jet')  # 备选：红-橙-黄-绿-蓝配色

class Diffusion_DCbase_Summary(BaseSummary):
    """
    DiffusionDepth训练的摘要类，负责日志记录、TensorBoard可视化和结果保存

    继承自BaseSummary（提供add_scalar、add_image、flush等TensorBoard接口）
    """
    def __init__(self, log_dir, mode, args, loss_name, metric_name, is_final_test=False):
        """
        初始化摘要记录器

        参数：
            log_dir (str): 日志保存目录（如 'results/DEM_exp1'）
            mode (str): 模式 - 'train', 'val', 'test'
            args: 训练配置参数
            loss_name (list): 损失函数名称列表（如 ['L1', 'L2', 'DDIM', 'MFDE']）
            metric_name (list): 评估指标名称列表（如 ['RMSE', 'MAE', 'D1', 'D2', 'D3', 'REL']）
            is_final_test (bool): 是否为最终测试（训练完成后的测试）
        """
        assert mode in ['train', 'val', 'test'], \
            "mode should be one of ['train', 'val', 'test'] " \
            "but got {}".format(mode)

        # 调用父类初始化（创建TensorBoard writer和日志文件）
        super(Diffusion_DCbase_Summary, self).__init__(log_dir, mode, args, is_final_test)

        self.log_dir = log_dir
        self.mode = mode
        self.args = args

        # 损失和指标的累积列表（每个batch调用add()时添加，update()时聚合）
        self.loss = []
        self.metric = []

        self.loss_name = loss_name      # 例如：['L1', 'L2', 'DDIM', 'MFDE']
        self.metric_name = metric_name  # 例如：['RMSE', 'MAE', 'D1', 'D2', 'D3', 'REL']

        self.path_output = None  # 当前保存路径（在save()中动态设置）

        # 样本文件名记录文件（记录每个epoch的TensorBoard显示样本）
        self.f_summary_filenames = os.path.join(
            log_dir, mode + '_summary_filenames.txt'
        )

        # ImageNet标准归一化参数（RGB图像预训练模型的标准）
        # 注意：DEM数据（7通道）使用自定义归一化，这些参数仅用于原始3通道RGB数据
        self.img_mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        self.img_std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)

    def update(self, global_step, sample, output):
        """
        每个epoch结束后调用，聚合并记录损失/指标到TensorBoard和文本日志

        工作流程：
        1. 聚合损失：将整个epoch的损失（来自add()）拼接并求平均
        2. 记录到TensorBoard：使用add_scalar()记录每个损失/指标的标量值
        3. 写入文本日志：保存到 {log_dir}/{mode}_loss.txt 和 {mode}_metric.txt
        4. 生成可视化图像：拼接RGB、深度图、预测结果，记录到TensorBoard
        5. 重置累积列表：清空self.loss和self.metric，准备下一个epoch

        参数：
            global_step (int): 当前epoch编号（用于TensorBoard的X轴）
            sample (dict): 数据样本，包含 'rgb', 'dep', 'gt' 等
            output (dict): 模型输出，包含 'pred', 'confidence', 'gamma' 等
        """
        # ========== 第1部分：处理损失函数 ==========
        if self.loss_name is not None and len(self.loss) > 0:
            # 拼接整个epoch的损失（每个batch的损失在add()中添加到self.loss）
            # 形状：(num_batches, num_loss_types) → (1, num_loss_types)
            self.loss = np.concatenate(self.loss, axis=0)
            self.loss = np.mean(self.loss, axis=0, keepdims=True)  # 对所有batch求平均

            # 构建打印消息
            msg = [" {:<9s}|  ".format('Loss')]
            for idx, loss_type in enumerate(self.loss_name):
                val = self.loss[0, idx]
                # 记录到TensorBoard（例如：'Loss/L1', 'Loss/L2', 'Loss/DDIM', 'Loss/MFDE'）
                self.add_scalar('Loss/' + loss_type, val, global_step)

                msg += ["{:<s}: {:.4f}  ".format(loss_type, val)]

                # 每10个损失换行（避免一行太长）
                if (idx + 1) % 10 == 0:
                    msg += ["\n             "]

            msg = "".join(msg)
            print(msg)

            # 写入文本日志文件（例如：results/DEM_exp1/train_loss.txt）
            f_loss = open(self.f_loss, 'a')
            f_loss.write('{:04d} | {}\n'.format(global_step, msg))
            f_loss.close()

        # ========== 第2部分：处理评估指标 ==========
        if self.metric_name is not None and len(self.metric) > 0:
            # 拼接整个epoch的指标（每个batch的指标在add()中添加到self.metric）
            # 形状：(num_batches, num_metrics) → (1, num_metrics)
            self.metric = np.concatenate(self.metric, axis=0)
            self.metric = np.mean(self.metric, axis=0, keepdims=True)  # 对所有batch求平均

            # 构建打印消息
            msg = [" {:<9s}|  ".format('Metric')]
            for idx, name in enumerate(self.metric_name):
                val = self.metric[0, idx]
                # 记录到TensorBoard（例如：'Metric/RMSE', 'Metric/MAE', 'Metric/D1'等）
                self.add_scalar('Metric/' + name, val, global_step)

                msg += ["{:<s}: {:.4f}  ".format(name, val)]

                # 每10个指标换行
                if (idx + 1) % 10 == 0:
                    msg += ["\n             "]

            msg = "".join(msg)
            print(msg)

            # 写入文本日志文件（例如：results/DEM_exp1/train_metric.txt）
            f_metric = open(self.f_metric, 'a')
            f_metric.write('{:04d} | {}\n'.format(global_step, msg))
            f_metric.close()

        # ========== 第3部分：准备可视化数据 ==========
        # 反归一化处理（Un-normalization）
        # 注意：DEM数据有7通道（3个RGB波段 + 4个方向深度图）
        # DEM数据使用norm_config.json进行逐图归一化（不是ImageNet归一化）
        # 因此跳过ImageNet反归一化，仅提取前3通道RGB用于可视化
        rgb = sample['rgb'].detach()

        # 根据通道数判断数据类型并提取RGB
        if rgb.shape[1] == 7:
            # DEM数据：7通道，提取前3个RGB通道，数据已在[0,1]范围内
            rgb = rgb[:, 0:3, :, :].data.cpu().numpy()
        elif rgb.shape[1] == 5:
            # 兼容旧版5通道数据
            rgb = rgb[:, 0:3, :, :].data.cpu().numpy()
        elif rgb.shape[1] == 3:
            # 原始3通道情况：应用ImageNet反归一化
            # 公式：rgb = rgb * std + mean
            rgb.mul_(self.img_std.type_as(rgb)).add_(self.img_mean.type_as(rgb))
            rgb = rgb.data.cpu().numpy()
        else:
            # 其他情况：不进行反归一化
            rgb = rgb.data.cpu().numpy()

        # 提取深度相关数据并转移到CPU
        dep = sample.get('low_dem', sample['dep']).detach().data.cpu().numpy()  # low-resolution DEM for TensorBoard
        gt = sample['gt'].detach().data.cpu().numpy()             # 真值深度图
        pred = output['pred'].detach().data.cpu().numpy()         # 模型预测的深度图
        print(output.keys())  # 调试：打印输出字典的所有键

        # 可选字段：精炼深度图（如果模型输出包含）
        if 'refineddepth' in output.keys():
            refineddepth = output['refineddepth'].detach().data.cpu().numpy()

        # 可选字段：置信度图（某些模型输出预测的置信度）
        if output['confidence'] is not None:
            confidence = output['confidence'].data.cpu().numpy()
        else:
            confidence = np.zeros_like(dep)  # 没有置信度则填充0

        # 限制可视化数量（避免TensorBoard图像过多）
        num_summary = rgb.shape[0]  # 当前batch的样本数
        if num_summary > self.args.num_summary:
            num_summary = self.args.num_summary  # 最多显示num_summary张图

            # 裁剪到前num_summary个样本
            rgb = rgb[0:num_summary, :, :, :]
            dep = dep[0:num_summary, :, :, :]
            gt = gt[0:num_summary, :, :, :]
            pred = pred[0:num_summary, :, :, :]
            if 'refineddepth' in output.keys():
                refineddepth = refineddepth[0:num_summary, :, :, :]
            confidence = confidence[0:num_summary, :, :, :]

        # ========== 记录TensorBoard显示的样本文件名 ==========
        # 保存到txt文件，格式：epoch | 文件名1 | 文件名2 | ...
        if 'filename' in sample:
            with open(self.f_summary_filenames, 'a') as f:
                filenames = sample['filename'][0:num_summary]  # 获取前num_summary个文件名
                filenames_str = ' | '.join(filenames)
                f.write('{:04d} | {}\n'.format(global_step, filenames_str))
                print(f"\n[{self.mode.upper()} TensorBoard样本] Epoch {global_step}:")
                for i, fname in enumerate(filenames):
                    print(f"  样本{i+1}: {fname}")


        # 裁剪数值范围（避免异常值影响可视化）
        rgb = np.clip(rgb, a_min=0, a_max=1.0)                    # RGB在[0,1]
        dep = np.clip(dep, a_min=0, a_max=self.args.max_depth)    # 深度在[0, max_depth]
        gt = np.clip(gt, a_min=0, a_max=self.args.max_depth)
        pred = np.clip(pred, a_min=0, a_max=self.args.max_depth)
        if 'refineddepth' in output.keys():
            refineddepth = np.clip(refineddepth, a_min=0, a_max=self.args.max_depth)
        confidence = np.clip(confidence, a_min=0, a_max=1.0)      # 置信度在[0,1]

        # ========== 第4部分：生成可视化图像 ==========
        # 对每个样本生成一个可视化条带（水平拼接RGB、深度图、预测、真值、置信度）
        list_img = []

        for b in range(0, num_summary):
            # 提取单个样本的数据
            rgb_tmp = rgb[b, 0:3, :, :]        # (3, H, W) - 只提取前3通道（RGB），兼容所有input_mode
            dep_tmp = dep[b, 0, :, :]          # cop_10m / low-resolution DEM
            gt_tmp = gt[b, 0, :, :]
            pred_tmp = pred[b, 0, :, :]
            if 'refineddepth' in output.keys():
                refineddepth_tmp = refineddepth[b, 0, :, :]
            confidence_tmp = confidence[b, 0, :, :]

            # 归一化深度到[0, 255]范围（为了应用colormap）
            dep_tmp = 255.0 * dep_tmp / self.args.max_depth
            gt_tmp = 255.0 * gt_tmp / self.args.max_depth
            pred_tmp = 255.0 * pred_tmp / self.args.max_depth
            if 'refineddepth' in output.keys():
                refineddepth_tmp = 255.0 * refineddepth_tmp / self.args.max_depth
            confidence_tmp = 255.0 * confidence_tmp  # 已经在[0,1]，直接乘255

            # 应用颜色映射（将灰度深度图转换为彩色伪彩图）
            # cm是plasma colormap：紫色(低值) → 蓝色 → 绿色 → 黄色(高值)
            dep_tmp = cm(dep_tmp.astype('uint8'))           # (H, W, 4) - RGBA
            gt_tmp = cm(gt_tmp.astype('uint8'))
            pred_tmp = cm(pred_tmp.astype('uint8'))
            if 'refineddepth' in output.keys():
                refineddepth_tmp = cm(refineddepth_tmp.astype('uint8'))
            confidence_tmp = cm(confidence_tmp.astype('uint8'))

            # 转换为CHW格式（去掉Alpha通道，只保留RGB）
            # (H, W, 4) → (H, W, 3) → (3, H, W)
            dep_tmp = np.transpose(dep_tmp[:, :, :3], (2, 0, 1))
            gt_tmp = np.transpose(gt_tmp[:, :, :3], (2, 0, 1))
            pred_tmp = np.transpose(pred_tmp[:, :, :3], (2, 0, 1))
            if 'refineddepth' in output.keys():
                refineddepth_tmp = np.transpose(refineddepth_tmp[:, :, :3], (2, 0, 1))
            confidence_tmp = np.transpose(confidence_tmp[:, :, :3], (2, 0, 1))

            # 水平拼接所有图像（axis=1是宽度方向）
            # 拼接顺序：RGB | GT | Prediction | cop_10m | Confidence
            # 形状：(3, H, 5*W)
            img = np.concatenate((rgb_tmp, gt_tmp, pred_tmp, dep_tmp,
                                  confidence_tmp), axis=1)

            list_img.append(img)

        # 垂直拼接所有样本的可视化条带（axis=2是高度方向）
        # 形状：(3, num_summary*H, 5*W)
        img_total = np.concatenate(list_img, axis=2)
        img_total = torch.from_numpy(img_total)

        # 记录图像到TensorBoard（例如：'train/images', 'val/images', 'test/images'）
        self.add_image(self.mode + '/images', img_total, global_step)

        # 可选：记录gamma参数（某些模型的超参数）
        if output['gamma'] is not None:
            self.add_scalar('Etc/gamma', output['gamma'], global_step)
        else:
            pass

        # 刷新TensorBoard缓冲区，确保数据写入磁盘
        self.flush()

        # ========== 第5部分：重置累积列表 ==========
        # 清空损失和指标列表，准备下一个epoch
        self.loss = []
        self.metric = []

    def save(self, epoch, idx, sample, output):
        """
        保存单个样本的预测结果到磁盘（DEM数据专用版本）

        输出文件结构：
        {log_dir}/{mode}/epoch{epoch:04d}/{idx:08d}/
        ├── 01_rgb.png              # RGB卫星影像
        ├── 02_depth_0.png          # 深度图0°（灰度）
        ├── 03_depth_180.png        # 深度图180°（灰度）
        ├── 04_gt.png               # DEM真值（灰度）
        ├── 05_pred.png             # 预测深度图（灰度）
        ├── 06_error_map.png        # 误差图（彩色plasma，动态范围）
        ├── 07_comparison.png       # 对比网格图（2×3布局）
        └── pred_raw.npy            # 原始预测值（numpy格式）

        参数：
            epoch (int): 当前epoch编号
            idx (int): 当前样本索引
            sample (dict): 输入数据
            output (dict): 模型输出
        """
        with torch.no_grad():
            # ========== 提取数据 ==========
            rgb = sample['rgb'].detach()          # (B, C, H, W) - C取决于input_mode
            pred = output['pred'].detach()        # (B, 1, H, W)
            gt = sample['gt'].detach()            # (B, 1, H, W)
            norm_params = sample['norm_params']   # 归一化参数（列表）

            # 提取第一个样本并转移到CPU
            rgb_full = rgb[0, :, :, :].data.cpu().numpy()      # (C, H, W)
            pred_norm = pred[0, 0, :, :].data.cpu().numpy()    # (H, W)
            gt_norm = gt[0, 0, :, :].data.cpu().numpy()        # (H, W)
            norm_param = norm_params[0]  # 第一个样本的归一化参数

            # 检测输入通道数
            num_channels = rgb_full.shape[0]

            # ========== 1. RGB图像（前3通道） ==========
            rgb_img = rgb_full[0:3, :, :]  # (3, H, W)
            rgb_img = 255.0 * np.transpose(rgb_img, (1, 2, 0))  # (H, W, 3)
            rgb_img = np.clip(rgb_img, 0, 255).astype('uint8')

            # ========== 2. 深度图/阴影图（根据通道数动态处理） ==========
            has_depth = (num_channels == 7)  # rgb_depth4 或 rgb_depth4_highpass
            has_shadow = (num_channels == 4)  # rgb_shadow

            if has_depth:
                # 提取4个方向深度图
                depth_0 = rgb_full[3, :, :]    # (H, W)，已归一化到[0,1]
                depth_90 = rgb_full[4, :, :]   # (H, W)，已归一化到[0,1]
                depth_180 = rgb_full[5, :, :]  # (H, W)，已归一化到[0,1]
                depth_270 = rgb_full[6, :, :]  # (H, W)，已归一化到[0,1]
                shadow = None
            elif has_shadow:
                # rgb_shadow模式：提取阴影图（第4通道）
                shadow = rgb_full[3, :, :]  # (H, W)，已归一化到[0,1]
                depth_0 = depth_90 = depth_180 = depth_270 = None
            else:
                # rgb_only模式（3通道），不显示深度图和阴影图
                depth_0 = depth_90 = depth_180 = depth_270 = None
                shadow = None

            # ========== 4. 反归一化到物理空间（米） ==========
            base_min = norm_param.get('cop_10m_min', norm_param['dem_10m_min'])
            base_range = norm_param.get('cop_10m_range', norm_param['dem_10m_range'])

            pred_real = pred_norm * base_range + base_min
            gt_real = gt_norm * base_range + base_min

            # ========== 5. 计算误差图（物理空间） ==========
            error_map = np.abs(pred_real - gt_real)  # 单位：米

            # ========== 6. 灰度图可视化（各自归一化） ==========
            if has_depth:
                # Depth 0° 灰度图
                depth_0_vis = (depth_0 * 255.0).astype('uint8')

                # Depth 90° 灰度图
                depth_90_vis = (depth_90 * 255.0).astype('uint8')

                # Depth 180° 灰度图
                depth_180_vis = (depth_180 * 255.0).astype('uint8')

                # Depth 270° 灰度图
                depth_270_vis = (depth_270 * 255.0).astype('uint8')

                shadow_vis = None
            elif has_shadow:
                # rgb_shadow模式：阴影图灰度图
                shadow_vis = (shadow * 255.0).astype('uint8')

                # 深度图占位（不使用）
                depth_0_vis = depth_90_vis = depth_180_vis = depth_270_vis = None
            else:
                # rgb_only模式，创建占位图（黑色，不使用）
                h, w = rgb_img.shape[:2]
                depth_0_vis = np.zeros((h, w), dtype='uint8')
                depth_90_vis = np.zeros((h, w), dtype='uint8')
                depth_180_vis = np.zeros((h, w), dtype='uint8')
                depth_270_vis = np.zeros((h, w), dtype='uint8')
                shadow_vis = None

            # GT 灰度图（各自归一化）
            gt_vis = (gt_norm * 255.0).astype('uint8')

            # Pred 灰度图（各自归一化）
            pred_vis = (pred_norm * 255.0).astype('uint8')

            # ========== 7. 误差图可视化（动态范围plasma） ==========
            # 动态归一化到[0,1]
            error_min = error_map.min()
            error_max = error_map.max()
            if error_max > error_min:
                error_vis = (error_map - error_min) / (error_max - error_min)
            else:
                error_vis = np.zeros_like(error_map)

            # 应用plasma颜色映射
            error_colored = (255.0 * cm(error_vis)).astype('uint8')

            # ========== 8. 转换为PIL Image ==========
            rgb_pil = Image.fromarray(rgb_img, 'RGB')

            if has_depth:
                depth_0_pil = Image.fromarray(depth_0_vis, 'L')
                depth_90_pil = Image.fromarray(depth_90_vis, 'L')
                depth_180_pil = Image.fromarray(depth_180_vis, 'L')
                depth_270_pil = Image.fromarray(depth_270_vis, 'L')
                shadow_pil = None
            elif has_shadow:
                shadow_pil = Image.fromarray(shadow_vis, 'L')
                depth_0_pil = depth_90_pil = depth_180_pil = depth_270_pil = None
            else:
                # rgb_only模式
                depth_0_pil = depth_90_pil = depth_180_pil = depth_270_pil = None
                shadow_pil = None

            gt_pil = Image.fromarray(gt_vis, 'L')
            pred_pil = Image.fromarray(pred_vis, 'L')
            error_pil = Image.fromarray(error_colored[:, :, :3], 'RGB')  # 去掉Alpha通道

            # ========== 9. 创建保存目录 ==========
            self.path_output = '{}/{}/epoch{:04d}/{:08d}'.format(
                self.log_dir, self.mode, epoch, idx)
            os.makedirs(self.path_output, exist_ok=True)

            # ========== 10. 保存所有图片 ==========
            path_save_rgb = '{}/01_rgb.png'.format(self.path_output)
            path_save_depth_0 = '{}/02_depth_0.png'.format(self.path_output)
            path_save_depth_90 = '{}/03_depth_90.png'.format(self.path_output)
            path_save_depth_180 = '{}/04_depth_180.png'.format(self.path_output)
            path_save_depth_270 = '{}/05_depth_270.png'.format(self.path_output)
            path_save_shadow = '{}/02_shadow.png'.format(self.path_output)  # 阴影图
            path_save_gt = '{}/06_gt.png'.format(self.path_output)
            path_save_pred = '{}/07_pred.png'.format(self.path_output)
            path_save_error = '{}/08_error_map.png'.format(self.path_output)
            path_save_comparison = '{}/09_comparison.png'.format(self.path_output)
            path_save_raw = '{}/pred_raw.npy'.format(self.path_output)

            rgb_pil.save(path_save_rgb)

            # 只在有深度图时保存深度图文件
            if has_depth:
                depth_0_pil.save(path_save_depth_0)
                depth_90_pil.save(path_save_depth_90)
                depth_180_pil.save(path_save_depth_180)
                depth_270_pil.save(path_save_depth_270)

            # 只在有阴影图时保存阴影图文件
            if has_shadow:
                shadow_pil.save(path_save_shadow)

            gt_pil.save(path_save_gt)
            pred_pil.save(path_save_pred)
            error_pil.save(path_save_error)

            # 保存原始预测值（物理空间，单位：米）
            np.save(path_save_raw, pred_real)

            # ========== 11. 生成对比网格图（根据输入模式调整布局） ==========
            if has_depth:
                # rgb_depth4模式：2×3布局，显示RGB + 深度图 + 预测结果
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))

                # 第一行：输入
                axes[0, 0].imshow(rgb_img)
                axes[0, 0].set_title('RGB Image', fontsize=14, fontweight='bold')
                axes[0, 0].axis('off')

                axes[0, 1].imshow(depth_0_vis, cmap='gray', vmin=0, vmax=255)
                axes[0, 1].set_title('Depth 0°', fontsize=14, fontweight='bold')
                axes[0, 1].axis('off')

                axes[0, 2].imshow(depth_180_vis, cmap='gray', vmin=0, vmax=255)
                axes[0, 2].set_title('Depth 180°', fontsize=14, fontweight='bold')
                axes[0, 2].axis('off')

                # 第二行：输出
                axes[1, 0].imshow(gt_vis, cmap='gray', vmin=0, vmax=255)
                axes[1, 0].set_title('GT DEM', fontsize=14, fontweight='bold')
                axes[1, 0].axis('off')

                axes[1, 1].imshow(pred_vis, cmap='gray', vmin=0, vmax=255)
                axes[1, 1].set_title('Prediction', fontsize=14, fontweight='bold')
                axes[1, 1].axis('off')

                # 误差图（彩色）
                im = axes[1, 2].imshow(error_map, cmap='plasma', vmin=error_min, vmax=error_max)
                axes[1, 2].set_title(f'Error Map\n({error_min:.2f}m - {error_max:.2f}m)',
                                    fontsize=14, fontweight='bold')
                axes[1, 2].axis('off')

                # 添加colorbar
                cbar = plt.colorbar(im, ax=axes[1, 2], fraction=0.046, pad=0.04)
                cbar.set_label('Error (m)', fontsize=12)

            elif has_shadow:
                # rgb_shadow模式：2×3布局，显示RGB + 阴影图 + 预测结果
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))

                # 第一行：输入
                axes[0, 0].imshow(rgb_img)
                axes[0, 0].set_title('RGB Image', fontsize=14, fontweight='bold')
                axes[0, 0].axis('off')

                axes[0, 1].imshow(shadow_vis, cmap='gray', vmin=0, vmax=255)
                axes[0, 1].set_title('Shadow Map (Binary)', fontsize=14, fontweight='bold')
                axes[0, 1].axis('off')

                axes[0, 2].imshow(gt_vis, cmap='gray', vmin=0, vmax=255)
                axes[0, 2].set_title('GT DEM', fontsize=14, fontweight='bold')
                axes[0, 2].axis('off')

                # 第二行：输出
                axes[1, 0].imshow(pred_vis, cmap='gray', vmin=0, vmax=255)
                axes[1, 0].set_title('Prediction', fontsize=14, fontweight='bold')
                axes[1, 0].axis('off')

                # 误差图（彩色）
                im = axes[1, 1].imshow(error_map, cmap='plasma', vmin=error_min, vmax=error_max)
                axes[1, 1].set_title(f'Error Map\n({error_min:.2f}m - {error_max:.2f}m)',
                                    fontsize=14, fontweight='bold')
                axes[1, 1].axis('off')

                # 添加colorbar
                cbar = plt.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)
                cbar.set_label('Error (m)', fontsize=12)

                # 留空右下角（或可添加其他可视化）
                axes[1, 2].axis('off')

            else:
                # rgb_only模式：2×2布局，只显示RGB + 预测结果
                fig, axes = plt.subplots(2, 2, figsize=(10, 10))

                # 第一行：输入
                axes[0, 0].imshow(rgb_img)
                axes[0, 0].set_title('RGB Image (Only Input)', fontsize=14, fontweight='bold')
                axes[0, 0].axis('off')

                axes[0, 1].imshow(gt_vis, cmap='gray', vmin=0, vmax=255)
                axes[0, 1].set_title('GT DEM', fontsize=14, fontweight='bold')
                axes[0, 1].axis('off')

                # 第二行：输出
                axes[1, 0].imshow(pred_vis, cmap='gray', vmin=0, vmax=255)
                axes[1, 0].set_title('Prediction', fontsize=14, fontweight='bold')
                axes[1, 0].axis('off')

                # 误差图（彩色）
                im = axes[1, 1].imshow(error_map, cmap='plasma', vmin=error_min, vmax=error_max)
                axes[1, 1].set_title(f'Error Map\n({error_min:.2f}m - {error_max:.2f}m)',
                                    fontsize=14, fontweight='bold')
                axes[1, 1].axis('off')

                # 添加colorbar
                cbar = plt.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)
                cbar.set_label('Error (m)', fontsize=12)

            plt.tight_layout()
            plt.savefig(path_save_comparison, dpi=150, bbox_inches='tight')
            plt.close()

            # print(f'Saved results to: {self.path_output}')
