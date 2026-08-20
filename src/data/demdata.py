"""
DEM数据集加载器 - 支持7通道输入（RGB + 4个方向深度图）

数据格式：
- Sen_Q1_1_stretch: RGB遥感影像 (.tif, 256x256x3)
- Depth_Sen_Q1_1_0: 深度图0° (.tif, 256x256)
- Depth_Sen_Q1_1_90: 深度图90° (.tif, 256x256)
- Depth_Sen_Q1_1_180: 深度图180° (.tif, 256x256)
- Depth_Sen_Q1_1_270: 深度图270° (.tif, 256x256)
- cop: 低分DEM (.tif, float32, 256x256)

归一化策略：
- 逐图归一化（per-image normalization）
- RGB分通道归一化到[0, 1]
- 4个深度图分别归一化到[0, 1]
- GT归一化到[0, 1]，记录反归一化参数
"""

import os
import numpy as np
import json
import random
from . import BaseDataset

from PIL import Image
import torch
import torchvision.transforms.functional as TF
import tifffile

# ==================== 数据集类 ====================

class DEMData(BaseDataset):
    def __init__(self, args, mode):
        super(DEMData, self).__init__(args, mode)

        self.args = args
        self.mode = mode

        if mode not in ['train', 'val', 'test']:
            raise NotImplementedError(f"Mode {mode} not supported")

        self.height = 256
        self.width = 256

        self.augment = self.args.augment if mode == 'train' else False

        # 加载归一化配置（RGB和4个深度图的per-image归一化）
        norm_config_path = os.path.join(
            os.path.dirname(self.args.split_json),
            'norm_config.json'
        )

        if not os.path.exists(norm_config_path):
            raise FileNotFoundError(
                f"归一化配置文件不存在: {norm_config_path}\n"
                f"请先运行 claude/scan_data_range.py 生成配置文件"
            )

        with open(norm_config_path, 'r', encoding='utf-8') as f:
            self.norm_config = json.load(f)

        if self.norm_config.get('version') != '2.0':
            raise ValueError(
                f"归一化配置版本不匹配，期望2.0，实际{self.norm_config.get('version')}"
            )

        # cop_10m 的 per-file 归一化参数已包含在 norm_config.json 中（generate_norm_config.py 生成）
        # 不再需要单独的 norm_config_fusion.json

        # 加载数据集划分
        with open(self.args.split_json, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
            self.sample_list = json_data[mode]

        print(f"[DEMData] {mode} 模式: 加载 {len(self.sample_list)} 个样本")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        # Load RGB, four directional depth maps, the HR DEM target, and the LR DEM.
        rgb, depth_0, depth_90, depth_180, depth_270, gt, low_dem, norm_params = self._load_data(idx)

        # 数据增强（仅训练时）
        if self.augment and self.mode == 'train':
            rgb, depth_0, depth_90, depth_180, depth_270, gt, low_dem = self._augment(
                rgb, depth_0, depth_90, depth_180, depth_270, gt, low_dem
            )

        # 转换为tensor
        rgb = TF.to_tensor(rgb)  # (3, H, W)
        depth_0 = TF.to_tensor(depth_0)  # (1, H, W)
        depth_90 = TF.to_tensor(depth_90)  # (1, H, W)
        depth_180 = TF.to_tensor(depth_180)  # (1, H, W)
        depth_270 = TF.to_tensor(depth_270)  # (1, H, W)
        gt = TF.to_tensor(gt)  # (1, H, W)
        low_dem = TF.to_tensor(low_dem)  # (1, H, W)

        # 根据input_mode组装输入
        if self.args.input_mode == 'rgb_only':
            # 方案1：纯RGB输入（3通道）
            input_tensor = rgb  # (3, H, W)
        elif self.args.input_mode == 'rgb_depth4':
            # 方案2：RGB + 4方向深度图（7通道）
            input_tensor = torch.cat([rgb, depth_0, depth_90, depth_180, depth_270], dim=0)  # (7, H, W)
        elif self.args.input_mode == 'rgb_depth4_highpass':
            # 方案3：RGB + 4方向高通滤波深度图（7通道）
            # 高通深度图已在_load_data中加载（通过depth_suffix='_highpass'切换文件夹）
            input_tensor = torch.cat([rgb, depth_0, depth_90, depth_180, depth_270], dim=0)  # (7, H, W)
        else:
            raise ValueError(f"Unknown input_mode: {self.args.input_mode}")

        # 构建样本字典
        # DEM data is dense (all pixels valid), unlike sparse KITTI depth
        # For dense GT scenario:
        # - dep: use GT as dense depth input (all pixels valid)
        # - depth_mask: all ones (all pixels are valid)
        # - depth_map: same as dep for dense case
        sample = {
            'rgb': input_tensor,  # (C, H, W) in [0, 1], C depends on input_mode
            'dep': gt,  # (1, H, W) dense depth input (same as GT for dense data)
            'gt': gt,  # (1, H, W) in [0, 1]
            'depth_mask': torch.ones_like(gt),  # (1, H, W) all ones (all valid)
            'depth_map': gt,  # (1, H, W) same as dep for dense case
            'low_dem': low_dem,  # (1, H, W) in [0, 1] - 低分DEM（用于方案B融合）
            'norm_params': norm_params,  # 反归一化参数（MFDE损失需要）
            'filename': self.sample_list[idx]
        }

        return sample

    def _load_data(self, idx):
        """加载单个样本的所有数据（7通道）"""

        filename = self.sample_list[idx]
        base_name = os.path.splitext(os.path.basename(filename))[0]

        # 获取归一化参数
        if base_name not in self.norm_config['files']:
            raise KeyError(f"文件 {base_name} 的归一化参数不存在于norm_config.json中")

        params = self.norm_config['files'][base_name]

        # 1. 读取Sen_Q1_1_stretch（RGB遥感影像）
        sen_path = os.path.join(self.args.dir_data, 'Sen_Q1_1_stretch', f"{base_name}.tif")
        sen_img = tifffile.imread(sen_path)  # (180, 180, 3)

        # RGB分通道归一化到[0, 1]
        R = sen_img[:, :, 0].astype(np.float32)
        G = sen_img[:, :, 1].astype(np.float32)
        B = sen_img[:, :, 2].astype(np.float32)

        R_norm = (R - params['Sen_Q1_1_stretch']['R_min']) / (
            params['Sen_Q1_1_stretch']['R_max'] - params['Sen_Q1_1_stretch']['R_min']
        )
        G_norm = (G - params['Sen_Q1_1_stretch']['G_min']) / (
            params['Sen_Q1_1_stretch']['G_max'] - params['Sen_Q1_1_stretch']['G_min']
        )
        B_norm = (B - params['Sen_Q1_1_stretch']['B_min']) / (
            params['Sen_Q1_1_stretch']['B_max'] - params['Sen_Q1_1_stretch']['B_min']
        )

        # 裁剪到[0, 1]（防止超出范围）
        R_norm = np.clip(R_norm, 0.0, 1.0)
        G_norm = np.clip(G_norm, 0.0, 1.0)
        B_norm = np.clip(B_norm, 0.0, 1.0)

        rgb_norm = np.stack([R_norm, G_norm, B_norm], axis=-1)  # (180, 180, 3)

        # 根据input_mode决定深度图文件夹后缀
        if self.args.input_mode == 'rgb_depth4_highpass':
            depth_suffix = '_highpass'  # 使用高通滤波版本
        else:
            depth_suffix = ''  # 使用原始版本

        # 2. 读取Depth_Sen_Q1_1_0（深度图0°）
        depth_0_folder = f'Depth_Sen_Q1_1_0{depth_suffix}'
        depth_0_path = os.path.join(self.args.dir_data, depth_0_folder, f"{base_name}.tif")
        depth_0_img = tifffile.imread(depth_0_path).astype(np.float32)  # (180, 180)

        depth_0_norm = (depth_0_img - params[depth_0_folder]['min']) / (
            params[depth_0_folder]['max'] - params[depth_0_folder]['min']
        )
        depth_0_norm = np.clip(depth_0_norm, 0.0, 1.0)
        depth_0_norm = depth_0_norm[:, :, np.newaxis]  # (180, 180, 1)

        # 3. 读取Depth_Sen_Q1_1_90（深度图90°）
        depth_90_folder = f'Depth_Sen_Q1_1_90{depth_suffix}'
        depth_90_path = os.path.join(self.args.dir_data, depth_90_folder, f"{base_name}.tif")
        depth_90_img = tifffile.imread(depth_90_path).astype(np.float32)  # (180, 180)

        depth_90_norm = (depth_90_img - params[depth_90_folder]['min']) / (
            params[depth_90_folder]['max'] - params[depth_90_folder]['min']
        )
        depth_90_norm = np.clip(depth_90_norm, 0.0, 1.0)
        depth_90_norm = depth_90_norm[:, :, np.newaxis]  # (180, 180, 1)

        # 4. 读取Depth_Sen_Q1_1_180（深度图180°）
        depth_180_folder = f'Depth_Sen_Q1_1_180{depth_suffix}'
        depth_180_path = os.path.join(self.args.dir_data, depth_180_folder, f"{base_name}.tif")
        depth_180_img = tifffile.imread(depth_180_path).astype(np.float32)  # (180, 180)

        depth_180_norm = (depth_180_img - params[depth_180_folder]['min']) / (
            params[depth_180_folder]['max'] - params[depth_180_folder]['min']
        )
        depth_180_norm = np.clip(depth_180_norm, 0.0, 1.0)
        depth_180_norm = depth_180_norm[:, :, np.newaxis]  # (180, 180, 1)

        # 5. 读取Depth_Sen_Q1_1_270（深度图270°）
        depth_270_folder = f'Depth_Sen_Q1_1_270{depth_suffix}'
        depth_270_path = os.path.join(self.args.dir_data, depth_270_folder, f"{base_name}.tif")
        depth_270_img = tifffile.imread(depth_270_path).astype(np.float32)  # (180, 180)

        depth_270_norm = (depth_270_img - params[depth_270_folder]['min']) / (
            params[depth_270_folder]['max'] - params[depth_270_folder]['min']
        )
        depth_270_norm = np.clip(depth_270_norm, 0.0, 1.0)
        depth_270_norm = depth_270_norm[:, :, np.newaxis]  # (180, 180, 1)

        # 6. 读取dem_10m（GT真值DEM）
        dem_path = os.path.join(self.args.dir_data, 'dem_10m', f"{base_name}.tif")
        dem_img = tifffile.imread(dem_path).astype(np.float32)  # (180, 180), float32

        # 过滤无效值（< -1e10）
        INVALID_THRESHOLD = -1e10
        valid_mask = dem_img > INVALID_THRESHOLD

        # GT is supervised in the low-resolution DEM normalization space.
        # This keeps L1/L2 loss and test-time denormalization in the same coordinate system.
        gt_min = params['dem_10m']['min']
        gt_max = params['dem_10m']['max']
        gt_range = params['dem_10m']['range']
        cop_params = params.get('cop_10m') or params['cop']
        low_dem_min = cop_params['min']
        low_dem_max = cop_params['max']
        low_dem_range = cop_params['range']

        gt_norm = np.zeros_like(dem_img, dtype=np.float32)
        gt_norm[valid_mask] = (dem_img[valid_mask] - low_dem_min) / (low_dem_range + 1e-8)
        gt_norm = gt_norm[:, :, np.newaxis]  # (180, 180, 1), may be slightly outside [0, 1]

        # 7. 读取cop_10m（低分DEM，用于残差融合）
        low_dem_path = os.path.join(self.args.dir_data, 'cop', f"{base_name}.tif")
        low_dem_img = tifffile.imread(low_dem_path).astype(np.float32)  # (180, 180), float32

        # 过滤无效值（< -1e10，cop数据可能有负值高程，不应过滤）
        INVALID_THRESHOLD = -1e10
        low_dem_valid_mask = low_dem_img > INVALID_THRESHOLD

        # 使用逐文件归一化参数（兼容 cop_10m 和 cop 两种键名）
        cop_params = params.get('cop_10m') or params['cop']
        low_dem_min = cop_params['min']
        low_dem_max = cop_params['max']
        low_dem_range = cop_params['range']

        low_dem_norm = np.zeros_like(low_dem_img, dtype=np.float32)
        low_dem_norm[low_dem_valid_mask] = (low_dem_img[low_dem_valid_mask] - low_dem_min) / low_dem_range
        low_dem_norm = np.clip(low_dem_norm, 0.0, 1.0)
        low_dem_norm = low_dem_norm[:, :, np.newaxis]  # (180, 180, 1)

        # 保存反归一化参数（用于 metric 计算和可视化）
        # dem_10m: GT 的逐文件参数（直接反归一化 gt）
        # cop_10m: 低分 DEM 的逐文件参数（作为 pred 反归一化的高程锚点）
        norm_params = {
            'dem_10m_min': gt_min,
            'dem_10m_max': gt_max,
            'dem_10m_range': gt_range,
            'cop_10m_min': low_dem_min,
            'cop_10m_max': low_dem_max,
            'cop_10m_range': low_dem_range,
        }

        # 转换为PIL Image（便于后续数据增强）
        rgb_pil = Image.fromarray((rgb_norm * 255).astype(np.uint8))
        depth_0_pil = Image.fromarray((depth_0_norm[:, :, 0] * 255).astype(np.uint8))
        depth_90_pil = Image.fromarray((depth_90_norm[:, :, 0] * 255).astype(np.uint8))
        depth_180_pil = Image.fromarray((depth_180_norm[:, :, 0] * 255).astype(np.uint8))
        depth_270_pil = Image.fromarray((depth_270_norm[:, :, 0] * 255).astype(np.uint8))
        gt_pil = Image.fromarray(gt_norm[:, :, 0].astype(np.float32), mode='F')
        low_dem_pil = Image.fromarray((low_dem_norm[:, :, 0] * 255).astype(np.uint8))

        return rgb_pil, depth_0_pil, depth_90_pil, depth_180_pil, depth_270_pil, gt_pil, low_dem_pil, norm_params

    def _augment(self, rgb, depth_0, depth_90, depth_180, depth_270, gt, low_dem):
        """
        数据增强（训练时）

        注意：旋转时需要调整4个深度图的方向对应关系
        - 原始：[0°, 90°, 180°, 270°]
        - 旋转90°: [270°, 0°, 90°, 180°]（逆时针旋转，方向也逆时针移动）
        - 旋转180°: [180°, 270°, 0°, 90°]
        - 旋转270°: [90°, 180°, 270°, 0°]
        """

        # 随机水平翻转
        if random.random() > 0.5:
            rgb = TF.hflip(rgb)
            depth_0 = TF.hflip(depth_0)
            depth_90 = TF.hflip(depth_90)
            depth_180 = TF.hflip(depth_180)
            depth_270 = TF.hflip(depth_270)
            gt = TF.hflip(gt)
            low_dem = TF.hflip(low_dem)

        # 随机垂直翻转
        if random.random() > 0.5:
            rgb = TF.vflip(rgb)
            depth_0 = TF.vflip(depth_0)
            depth_90 = TF.vflip(depth_90)
            depth_180 = TF.vflip(depth_180)
            depth_270 = TF.vflip(depth_270)
            gt = TF.vflip(gt)
            low_dem = TF.vflip(low_dem)

        # 随机旋转（90度的倍数）
        if random.random() > 0.5:
            angle = random.choice([90, 180, 270])

            # 旋转RGB和GT
            rgb = TF.rotate(rgb, angle)
            gt = TF.rotate(gt, angle)
            low_dem = TF.rotate(low_dem, angle)

            # 旋转深度图并调整方向对应关系
            if angle == 90:
                # 逆时针旋转90°：0→270, 90→0, 180→90, 270→180
                depth_0_rot = TF.rotate(depth_270, 90)
                depth_90_rot = TF.rotate(depth_0, 90)
                depth_180_rot = TF.rotate(depth_90, 90)
                depth_270_rot = TF.rotate(depth_180, 90)
            elif angle == 180:
                # 旋转180°：0→180, 90→270, 180→0, 270→90
                depth_0_rot = TF.rotate(depth_180, 180)
                depth_90_rot = TF.rotate(depth_270, 180)
                depth_180_rot = TF.rotate(depth_0, 180)
                depth_270_rot = TF.rotate(depth_90, 180)
            else:  # angle == 270
                # 逆时针旋转270°（等价于顺时针90°）：0→90, 90→180, 180→270, 270→0
                depth_0_rot = TF.rotate(depth_90, 270)
                depth_90_rot = TF.rotate(depth_180, 270)
                depth_180_rot = TF.rotate(depth_270, 270)
                depth_270_rot = TF.rotate(depth_0, 270)

            # 更新深度图
            depth_0 = depth_0_rot
            depth_90 = depth_90_rot
            depth_180 = depth_180_rot
            depth_270 = depth_270_rot

        return rgb, depth_0, depth_90, depth_180, depth_270, gt, low_dem

# ==================== 反归一化工具函数 ====================

def denormalize_depth(pred_norm, norm_params, use_global=False):
    """
    反归一化深度预测（测试时使用）

    Args:
        pred_norm: 归一化的预测深度 (B, 1, H, W) in [0, 1]
        norm_params: 归一化参数字典列表 (batch中每个样本一个)
        use_global: 是否使用全局归一化参数（方案B融合模式），默认False（使用per-image参数）

    Returns:
        pred_denorm: 反归一化的深度 (B, 1, H, W) in 真实高程范围
    """
    batch_size = pred_norm.shape[0]
    pred_denorm = torch.zeros_like(pred_norm)

    for i in range(batch_size):
        if use_global:
            # 方案B融合模式：使用全局归一化参数
            gt_min = norm_params[i]['global_min']
            gt_range = norm_params[i]['global_range']
        else:
            # 原有模式：使用per-image归一化参数
            gt_min = norm_params[i]['cop_10m_min']
            gt_range = norm_params[i]['cop_10m_range']

        pred_denorm[i] = pred_norm[i] * gt_range + gt_min

    return pred_denorm
