import csv
import os
import random
import sys

import numpy as np
import torch
import tifffile
from torch.utils.data import DataLoader
from tqdm import tqdm


ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from config import args  # noqa: E402
from data import get as get_data  # noqa: E402
from model import get as get_model  # noqa: E402


INVALID_THRESHOLD = -1e10


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def custom_collate_fn(batch):
    batch_dict = {}
    norm_params_list = []
    filenames = []

    for sample in batch:
        if "norm_params" in sample:
            norm_params_list.append(sample["norm_params"])
        if "filename" in sample:
            filenames.append(sample["filename"])

        for key, value in sample.items():
            if key in ("norm_params", "filename"):
                continue
            batch_dict.setdefault(key, []).append(value)

    for key in batch_dict:
        batch_dict[key] = torch.stack(batch_dict[key], dim=0)

    if norm_params_list:
        batch_dict["norm_params"] = norm_params_list
    if filenames:
        batch_dict["filename"] = filenames

    return batch_dict


def load_model(args, device):
    if args.pretrain is None:
        raise ValueError("Please pass --pretrain /path/to/model.pt")
    if not os.path.exists(args.pretrain):
        raise FileNotFoundError(args.pretrain)

    model_cls = get_model(args)
    net = model_cls(args).to(device)

    checkpoint = torch.load(args.pretrain, map_location=device)
    state_dict = checkpoint["net"] if isinstance(checkpoint, dict) and "net" in checkpoint else checkpoint
    state_dict = {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }

    net.load_state_dict(state_dict, strict=True)

    net.eval()
    return net


def denormalize_with_cop_space(pred_norm, norm_params):
    base_min = norm_params.get("cop_10m_min", norm_params.get("dem_10m_min", 0.0))
    base_range = norm_params.get("cop_10m_range", norm_params.get("dem_10m_range", 1.0))
    return pred_norm * base_range + base_min


def load_raw_gt(args, filename, fallback_gt_norm, norm_params):
    base_name = os.path.splitext(os.path.basename(filename))[0]
    gt_path = os.path.join(args.dir_data, "dem_10m", base_name + ".tif")
    if os.path.exists(gt_path):
        return tifffile.imread(gt_path).astype(np.float32)
    return denormalize_with_cop_space(fallback_gt_norm, norm_params).astype(np.float32)


def calculate_metrics(pred_phys, gt_phys):
    mask = np.isfinite(gt_phys) & (gt_phys > INVALID_THRESHOLD)
    if not np.any(mask):
        return np.nan, np.nan

    diff = pred_phys[mask] - gt_phys[mask]
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    return rmse, mae


def save_array(array, output_path):
    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".npy":
        np.save(output_path, array.astype(np.float32))
    else:
        tifffile.imwrite(output_path, array.astype(np.float32))


def main():
    seed_everything(args.seed)
    print(f"Evaluation seed: {args.seed}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    output_dir = args.output_dir
    pred_dir = os.path.join(output_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    print(f"Device: {device}")
    print(f"Checkpoint: {args.pretrain}")
    print(f"Output dir: {output_dir}")

    net = load_model(args, device)

    dataset_cls = get_data(args)
    test_set = dataset_cls(args, "test")
    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_threads,
        pin_memory=True,
        drop_last=False,
        collate_fn=custom_collate_fn,
    )

    # Reset the sampling stream after model initialization, once per run.
    seed_everything(args.seed)
    rows = []
    with torch.no_grad():
        for sample in tqdm(test_loader, desc="Test inference", dynamic_ncols=True):
            sample_gpu = {
                key: val.to(device, non_blocking=True) if torch.is_tensor(val) else val
                for key, val in sample.items()
                if val is not None
            }

            output = net(sample_gpu)
            pred_norm = output["pred"][0, 0].detach().cpu().numpy().astype(np.float32)
            gt_norm = sample["gt"][0, 0].detach().cpu().numpy().astype(np.float32)
            norm_params = sample["norm_params"][0]
            filename = sample["filename"][0]
            base_name = os.path.splitext(os.path.basename(filename))[0]

            pred_phys = denormalize_with_cop_space(pred_norm, norm_params).astype(np.float32)
            gt_phys = load_raw_gt(args, filename, gt_norm, norm_params)
            rmse, mae = calculate_metrics(pred_phys, gt_phys)

            pred_path = os.path.join(pred_dir, base_name + ".tif")
            save_array(pred_phys, pred_path)

            rows.append(
                {
                    "filename": os.path.basename(filename),
                    "rmse": rmse,
                    "mae": mae,
                    "prediction": pred_path,
                }
            )
            tqdm.write(f"{os.path.basename(filename)}  RMSE={rmse:.4f}  MAE={mae:.4f}")

    csv_path = os.path.join(output_dir, "test_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "rmse", "mae", "prediction"])
        writer.writeheader()
        writer.writerows(rows)

    rmse_values = [row["rmse"] for row in rows if np.isfinite(row["rmse"])]
    mae_values = [row["mae"] for row in rows if np.isfinite(row["mae"])]
    avg_rmse = float(np.mean(rmse_values)) if rmse_values else np.nan
    avg_mae = float(np.mean(mae_values)) if mae_values else np.nan

    summary_path = os.path.join(output_dir, "test_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Joint direct test inference\n")
        f.write("=" * 60 + "\n")
        f.write(f"checkpoint: {args.pretrain}\n")
        f.write(f"eval_seed: {args.seed}\n")
        f.write(f"num_samples: {len(rows)}\n")
        f.write(f"avg_rmse_m: {avg_rmse:.6f}\n")
        f.write(f"avg_mae_m: {avg_mae:.6f}\n")
        f.write(f"predictions: {pred_dir}\n")
        f.write(f"metrics_csv: {csv_path}\n")

    print("\nDone.")
    print(f"Predictions: {pred_dir}")
    print(f"Metrics CSV: {csv_path}")
    print(f"Summary: {summary_path}")
    print(f"Average RMSE: {avg_rmse:.6f} m")
    print(f"Average MAE:  {avg_mae:.6f} m")


if __name__ == "__main__":
    main()
