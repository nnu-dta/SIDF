"""
Slope Loss - 坡度损失

约束预测深度图的梯度信息，使其与GT深度图的梯度一致。
使用Sobel算子计算梯度，并转换为坡度角度（弧度）进行约束。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


class SlopeLoss(nn.Module):
    """
    坡度损失：约束预测深度和GT深度的坡度角度一致性

    使用Sobel算子计算梯度，考虑10米/像素的DEM分辨率，
    最后转换为坡度角度（弧度，0-π/2）进行约束。

    设计要点：
    1. Sobel算子：3×3加权梯度，比中心差分更平滑、抗噪
    2. 物理分辨率：10米/像素，梯度有实际物理意义（米/米）
    3. 弧度输出：归一化到[0, π/2]≈[0, 1.57]，便于设置loss权重
    4. 固定权重：Sobel核不参与训练，保持物理意义
    """

    def __init__(self, args):
        super(SlopeLoss, self).__init__()

        self.args = args
        self.t_valid = 0.0001  # 深度有效性阈值
        self.epsilon = 1e-6    # 数值稳定性常数

        # 定义Sobel算子（固定，不训练）
        # x方向（水平）
        sobel_x = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=np.float32)

        # y方向（竖直）
        sobel_y = np.array([
            [-1, -2, -1],
            [ 0,  0,  0],
            [ 1,  2,  1]
        ], dtype=np.float32)

        # 归一化：除以(Sobel权重和 × 像素分辨率)
        # Sobel权重和 = 8 (|-1|+|-2|+|-1|+|1|+|2|+|1| = 8)
        # 像素分辨率 = 10.0米/像素（DEM物理分辨率）
        pixel_resolution = 10.0
        sobel_x = sobel_x / (8.0 * pixel_resolution)
        sobel_y = sobel_y / (8.0 * pixel_resolution)

        # 转换为(1, 1, 3, 3)的卷积核
        sobel_x = sobel_x.reshape(1, 1, 3, 3)
        sobel_y = sobel_y.reshape(1, 1, 3, 3)

        # 注册为buffer（不参与训练，但会保存在模型中）
        self.register_buffer('sobel_x', torch.from_numpy(sobel_x))
        self.register_buffer('sobel_y', torch.from_numpy(sobel_y))

    def forward(self, pred, gt, norm_params=None):
        """
        计算坡度损失（基于Sobel算子和弧度角约束）

        流程：
        1. 反归一化到物理空间（如果提供norm_params）
        2. 使用Sobel算子计算x、y方向梯度（dz/dx, dz/dy）
        3. 计算坡度：sqrt(dx^2 + dy^2)
        4. 转换为弧度角：arctan(slope)
        5. 计算pred和gt的角度差异

        Args:
            pred: (B, 1, H, W) 预测深度图（归一化到[0,1]）
            gt: (B, 1, H, W) GT深度图（归一化到[0,1]）
            norm_params: 可选，反归一化参数字典列表，每个元素包含：
                        {'dem_10m_min': 最小高程(米), 'dem_10m_range': 高程范围(米)}
                        如果提供，将在物理空间（米）计算坡度

        Returns:
            loss: 标量，坡度角度损失（单位：弧度，范围0-π/2）
        """

        # 2. 反归一化到物理空间（如果提供norm_params）
        if norm_params is not None:
            batch_size = pred.shape[0]
            pred_phys = torch.zeros_like(pred)
            gt_phys = torch.zeros_like(gt)

            for i in range(batch_size):
                base_min = norm_params[i].get('cop_10m_min', norm_params[i]['dem_10m_min'])
                base_range = norm_params[i].get('cop_10m_range', norm_params[i]['dem_10m_range'])

                pred_phys[i] = pred[i] * base_range + base_min
                gt_phys[i] = gt[i] * base_range + base_min

            pred = pred_phys
            gt = gt_phys

        # 3. 创建有效mask
        mask = torch.isfinite(gt).type_as(pred).detach()

        # 4. 使用Sobel算子计算梯度
        # padding=1保持输出尺寸为(B, 1, H, W)
        pred_grad_x = F.conv2d(pred, self.sobel_x, stride=1, padding=1)  # (B, 1, H, W)
        pred_grad_y = F.conv2d(pred, self.sobel_y, stride=1, padding=1)  # (B, 1, H, W)

        gt_grad_x = F.conv2d(gt, self.sobel_x, stride=1, padding=1)
        gt_grad_y = F.conv2d(gt, self.sobel_y, stride=1, padding=1)

        # 5. 计算坡度（梯度幅值）
        # Slope = sqrt((dz/dx)^2 + (dz/dy)^2)
        # 单位：米/米（无量纲）
        slope_pred = torch.sqrt(pred_grad_x ** 2 + pred_grad_y ** 2 + self.epsilon)  # (B, 1, H, W)
        slope_gt = torch.sqrt(gt_grad_x ** 2 + gt_grad_y ** 2 + self.epsilon)

        # 6. 转换为弧度角
        # Angle = arctan(slope)
        # 范围：[0, π/2] ≈ [0, 1.57]弧度
        angle_pred = torch.atan(slope_pred)  # (B, 1, H, W)
        angle_gt = torch.atan(slope_gt)

        # 6. 计算角度差异（带mask）
        angle_diff = torch.abs(angle_pred - angle_gt) * mask  # (B, 1, H, W)

        # 7. 计算损失
        loss = torch.sum(angle_diff, dim=[1, 2, 3])  # (B,)
        num_valid = torch.sum(mask, dim=[1, 2, 3])  # (B,)
        loss = loss / (num_valid + self.epsilon)  # (B,) - 每个样本的平均弧度误差

        # 8. 对batch求和
        loss = loss.sum()  # 标量

        return loss


# ==================== 测试代码 ====================
if __name__ == '__main__':
    print("测试SlopeLoss模块（Sobel + 10m分辨率 + 弧度）...")

    # 创建模拟参数
    class MockArgs:
        max_depth = 1

    args = MockArgs()

    # 创建模拟数据
    batch_size = 2
    height, width = 180, 180

    # 模拟地形：pred和gt有些许差异
    gt = torch.rand(batch_size, 1, height, width) * 3000  # [0, 3000]米
    pred = gt + torch.randn_like(gt) * 50  # 添加50米的噪声

    print(f"\n输入形状:")
    print(f"  pred: {pred.shape}")
    print(f"  gt: {gt.shape}")
    print(f"  深度范围: [{gt.min():.1f}, {gt.max():.1f}]米")

    # 创建损失函数
    slope_loss = SlopeLoss(args)

    # 验证Sobel核已注册为buffer
    print(f"\n✅ Sobel核已固定（不可训练）:")
    print(f"  sobel_x: {slope_loss.sobel_x.shape}")
    print(f"  sobel_y: {slope_loss.sobel_y.shape}")
    print(f"  sobel_x[0,0,1,:]: {slope_loss.sobel_x[0,0,1,:].numpy()}")  # 中间行：[-2, 0, 2] / 80

    # 计算损失
    loss = slope_loss(pred, gt)

    print(f"\n✅ SlopeLoss值: {loss.item():.6f} 弧度")
    print(f"✅ 输出是标量: {loss.dim() == 0}")
    print(f"✅ 损失范围合理: {0 <= loss.item() <= math.pi/2}")  # 弧度范围[0, π/2]

    # 验证梯度
    pred.requires_grad = True
    loss = slope_loss(pred, gt)
    loss.backward()

    print(f"\n✅ 梯度形状: {pred.grad.shape}")
    print(f"✅ 梯度范围: [{pred.grad.min():.6f}, {pred.grad.max():.6f}]")

    print("\n模块测试完成！")
    print("\n说明:")
    print("  - 使用Sobel算子（3×3加权）")
    print("  - 考虑10米/像素分辨率")
    print("  - 输出坡度弧度（0-π/2 ≈ 0-1.57）")
    print("  - 权重固定，不参与训练")
