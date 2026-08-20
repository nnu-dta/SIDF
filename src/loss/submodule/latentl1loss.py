"""
Latent L2 Loss - 潜空间L2损失（MSE）

在depth_transform编码后的潜空间计算L2（均方误差）。

潜空间特性：
- 维度：(B, 16, H/2, W/2)
- 值域：[-1, 1]（经过Tanh激活）
- 16个通道编码了深度信息的不同特征

作用：
直接约束扩散模型的潜空间表示，比在像素空间约束更直接，
因为扩散过程本身就是在潜空间进行的。

注：文件名保留latentl1loss.py是历史原因，实际实现为L2损失。
"""

import torch
import torch.nn as nn


class LatentL1Loss(nn.Module):
    """
    潜空间L2损失（MSE）

    计算pred和gt在潜空间（depth_transform编码后）的L2差异（均方误差）。

    注：类名保留LatentL1Loss是历史原因，实际实现为L2损失。

    Args:
        pred_latent: (B, C, H', W') 预测的潜空间表示，C通常为16
        gt_latent: (B, C, H', W') GT的潜空间表示

    Returns:
        loss: 标量，潜空间L2损失
    """

    def __init__(self, args):
        super(LatentL1Loss, self).__init__()
        self.args = args
        # 潜空间值域已被Tanh限制在[-1, 1]，不需要额外的clamp或mask

    def forward(self, pred_latent, gt_latent):
        """
        计算潜空间L2损失（MSE）

        Args:
            pred_latent: (B, C, H', W') 预测潜空间，C=16, H'=H/2, W'=W/2
            gt_latent: (B, C, H', W') GT潜空间

        Returns:
            loss: 标量
        """
        # ========== 2026-02-05: 修改为L2损失（MSE） ==========
        # 原来的L1损失：diff = torch.abs(pred_latent - gt_latent)
        # 修改为L2损失（均方误差）
        diff = (pred_latent - gt_latent) ** 2  # (B, C, H', W')

        # 对每个样本的所有元素求和（C × H' × W'）
        loss_per_sample = torch.sum(diff, dim=[1, 2, 3])  # (B,)

        # 计算每个样本的有效元素数（用于归一化）
        num_elements = (
            pred_latent.shape[1]  # 通道数C
            * pred_latent.shape[2]  # 高度H'
            * pred_latent.shape[3]  # 宽度W'
        )

        # 归一化：每个样本的平均MSE
        loss_per_sample = loss_per_sample / num_elements  # (B,)

        # 对batch求和
        loss = loss_per_sample.sum()  # 标量

        return loss


# ==================== 测试代码 ====================
if __name__ == '__main__':
    print("测试LatentL2Loss模块（实现为L2/MSE损失）...")

    # 创建模拟参数
    class MockArgs:
        pass

    args = MockArgs()

    # 创建模拟数据（模拟潜空间：16通道，90×90）
    batch_size = 2
    channels = 16
    height, width = 90, 90

    # 潜空间值域[-1, 1]
    pred_latent = torch.randn(batch_size, channels, height, width) * 0.5  # 模拟Tanh输出
    gt_latent = torch.randn(batch_size, channels, height, width) * 0.5

    print(f"\n输入形状:")
    print(f"  pred_latent: {pred_latent.shape}")
    print(f"  gt_latent: {gt_latent.shape}")
    print(f"  pred_latent范围: [{pred_latent.min():.3f}, {pred_latent.max():.3f}]")
    print(f"  gt_latent范围: [{gt_latent.min():.3f}, {gt_latent.max():.3f}]")

    # 创建损失函数
    latent_loss = LatentL1Loss(args)

    # 计算损失
    loss = latent_loss(pred_latent, gt_latent)

    print(f"\n✅ LatentL2Loss值（MSE）: {loss.item():.6f}")
    print(f"✅ 输出是标量: {loss.dim() == 0}")

    # 验证梯度
    pred_latent.requires_grad = True
    loss = latent_loss(pred_latent, gt_latent)
    loss.backward()

    print(f"✅ 梯度形状: {pred_latent.grad.shape}")
    print(f"✅ 梯度范围: [{pred_latent.grad.min():.6f}, {pred_latent.grad.max():.6f}]")

    print("\n模块测试完成！")
