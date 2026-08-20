import torch
import torch.nn.functional as F
from . import BaseMetric


def postprocess_pred(pred, sample, denorm_method='postprocess'):
    """反归一化预测 → 物理高程（米）。
    denorm_method='postprocess': 三公式（统计对齐+低频残差+回补）
    denorm_method='minmax': 直接用 dem_10m min/max 线性反归一化
    """
    low_dem     = sample.get('low_dem', None)
    norm_params = sample.get('norm_params', None)
    B      = pred.shape[0]
    result = torch.zeros_like(pred)
    for b in range(B):
        pred_b = pred[b, 0]
        p        = norm_params[b] if norm_params else {}
        gt_min   = p.get('dem_10m_min',   0.0)
        gt_range = p.get('dem_10m_range', 1.0)
        ld_min   = p.get('cop_10m_min',   gt_min)
        ld_range = p.get('cop_10m_range', gt_range)
        if denorm_method == 'postprocess' and low_dem is not None:
            cop_real = low_dem[b, 0].detach() * ld_range + ld_min
            D_abs    = cop_real.mean() + (cop_real.std() / (pred_b.std() + 1e-8)) * (pred_b - pred_b.mean())
            R        = _gaussian_blur(cop_real) - _gaussian_blur(D_abs)
            result[b, 0] = D_abs + R
        else:
            result[b, 0] = pred_b * ld_range + ld_min
    return result


def _gaussian_blur(x, sigma=5.0, kernel_size=15):
    # x: (H, W) → (H, W)
    coords = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - kernel_size // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).view(1, 1, kernel_size, kernel_size)
    return F.conv2d(x.view(1, 1, *x.shape), kernel, padding=kernel_size // 2)[0, 0]


class Diffusion_DCbase_Metric(BaseMetric):
    def __init__(self, args):
        super(Diffusion_DCbase_Metric, self).__init__(args)
        self.args = args
        self.t_valid = 0.0001
        self.metric_name = [
            'RMSE', 'MAE', 'iRMSE', 'iMAE', 'REL', 'D^1', 'D^2', 'D^3'
        ]

    def evaluate(self, sample, output, mode):
        with torch.no_grad():
            pred = output['pred'].detach()   # (B, 1, H, W), cop-normalized space
            gt   = sample['gt'].detach()     # (B, 1, H, W), cop-normalized space
            norm_params = sample.get('norm_params', None)
            B = pred.shape[0]

            if norm_params is not None:
                pred_real = torch.zeros_like(pred)
                gt_real = torch.zeros_like(gt)
                for b in range(B):
                    p = norm_params[b]
                    base_min = p.get('cop_10m_min', p.get('dem_10m_min', 0.0))
                    base_range = p.get('cop_10m_range', p.get('dem_10m_range', 1.0))
                    pred_real[b] = pred[b] * base_range + base_min
                    gt_real[b] = gt[b] * base_range + base_min
                pred = pred_real
                gt = gt_real

            pred_inv = 1.0 / (pred + 1e-8)
            gt_inv   = 1.0 / (gt   + 1e-8)

            mask      = torch.isfinite(gt) & (gt > self.t_valid)
            num_valid = mask.sum()

            pred     = pred[mask]
            gt       = gt[mask]
            pred_inv = pred_inv[mask]
            gt_inv   = gt_inv[mask]

            pred_inv[pred <= self.t_valid] = 0.0
            gt_inv[gt   <= self.t_valid]   = 0.0

            diff     = pred - gt
            diff_abs = torch.abs(diff)
            diff_sqr = torch.pow(diff, 2)

            rmse = torch.sqrt(diff_sqr.sum() / (num_valid + 1e-8))
            mae  = diff_abs.sum() / (num_valid + 1e-8)

            diff_inv     = pred_inv - gt_inv
            diff_inv_abs = torch.abs(diff_inv)
            diff_inv_sqr = torch.pow(diff_inv, 2)

            irmse = torch.sqrt(diff_inv_sqr.sum() / (num_valid + 1e-8))
            imae  = diff_inv_abs.sum() / (num_valid + 1e-8)

            rel = (diff_abs / (gt + 1e-8)).sum() / (num_valid + 1e-8)

            ratio = torch.max(gt / (pred + 1e-8), pred / (gt + 1e-8))
            del_1 = (ratio < 1.25   ).float().sum() / (num_valid + 1e-8)
            del_2 = (ratio < 1.25**2).float().sum() / (num_valid + 1e-8)
            del_3 = (ratio < 1.25**3).float().sum() / (num_valid + 1e-8)

            result = torch.stack([rmse, mae, irmse, imae, rel, del_1, del_2, del_3])
            result = torch.unsqueeze(result, dim=0).detach()

        return result
