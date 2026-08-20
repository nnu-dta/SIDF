import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm


ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from config import args  # noqa: E402
from data import get as get_data  # noqa: E402
from loss import get as get_loss  # noqa: E402
from metric import get as get_metric  # noqa: E402
from model import get as get_model  # noqa: E402
from summary import get as get_summary  # noqa: E402
import utility  # noqa: E402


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


def move_to_device(sample, device):
    return {
        key: val.to(device, non_blocking=True) if torch.is_tensor(val) else val
        for key, val in sample.items()
        if val is not None
    }


def make_train_loader(args):
    dataset_cls = get_data(args)
    train_set = dataset_cls(args, "train")

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_threads,
        pin_memory=True,
        drop_last=True,
        collate_fn=custom_collate_fn,
    )
    return train_loader


def build_model(args, device):
    model_cls = get_model(args)
    net = model_cls(args).to(device)

    if args.pretrain is not None:
        checkpoint = torch.load(args.pretrain, map_location=device)
        missing, unexpected = net.load_state_dict(checkpoint["net"], strict=False)
        print(f"Loaded pretrain: {args.pretrain}")
        if missing:
            print(f"Missing keys ({len(missing)}): {missing}")
        if unexpected:
            print(f"Unexpected keys ({len(unexpected)}): {unexpected}")

    return net


def run_epoch(
    loader,
    net,
    criterion,
    metric,
    writer,
    optimizer,
    scaler,
    device,
    epoch,
    train=True,
    phase_name=None,
):
    net.train(train)
    total_loss = 0.0
    num_batches = 0
    metric_values = []
    phase = phase_name or ("Train" if train else "Val")

    pbar = tqdm(loader, desc=f"{phase} {epoch:03d}", dynamic_ncols=True)
    for sample in pbar:
        sample = move_to_device(sample, device)

        if train:
            optimizer.zero_grad(set_to_none=True)

        use_amp = args.opt_level != "O0" and device.type == "cuda"
        with torch.set_grad_enabled(train):
            with autocast(enabled=use_amp):
                output = net(sample)
                # Keep the original method: output['pred'] is the final DEM
                # predicted directly by the fusion out conv.
                loss_sum, loss_val = criterion(sample, output)
                loss_sum = loss_sum / loader.batch_size

        if train:
            if use_amp:
                scaler.scale(loss_sum).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss_sum.backward()
                optimizer.step()

        metric_val = metric.evaluate(sample, output, phase.lower())
        metric_values.append(metric_val.detach().cpu())
        if writer is not None:
            writer.add(loss_val / loader.batch_size, metric_val)

        total_loss += float(loss_sum.detach().item())
        num_batches += 1
        pbar.set_postfix(loss=total_loss / max(num_batches, 1))

    if writer is not None and num_batches > 0:
        writer.update(epoch, sample, output)
        writer.save(epoch, 0, sample, output)

    if metric_values:
        metric_mean = torch.cat(metric_values, dim=0).mean(dim=0)
    else:
        metric_mean = None

    return total_loss / max(num_batches, 1), metric_mean


def save_checkpoint(args, net, optimizer, scheduler, epoch):
    os.makedirs(args.save_dir, exist_ok=True)
    name = f"model_{epoch:05d}.pt"
    path = os.path.join(args.save_dir, name)
    torch.save(
        {
            "net": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "args": args,
            "epoch": epoch,
        },
        path,
    )
    return path


def cleanup_epoch_checkpoints(save_dir, keep_latest=2):
    checkpoints = []
    for name in os.listdir(save_dir):
        if not (name.startswith("model_") and name.endswith(".pt")):
            continue
        stem = name[len("model_"):-len(".pt")]
        if not stem.isdigit():
            continue
        checkpoints.append((int(stem), os.path.join(save_dir, name)))

    checkpoints.sort(key=lambda item: item[0])
    stale = checkpoints[:-keep_latest]
    for _, path in stale:
        try:
            os.remove(path)
            print(f"Removed old checkpoint: {path}")
        except OSError as exc:
            print(f"Warning: failed to remove old checkpoint {path}: {exc}")


def main():
    seed_everything(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, "args_joint_direct.json"), "w") as f:
        json.dump(vars(args), f, indent=4)

    if args.no_low_dem:
        raise ValueError("Do not use --no_low_dem for joint direct fusion training.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("Joint direct mode: diffusion + fusion are trained together from scratch.")
    print("Original output semantics are preserved: output['pred'] is final HR DEM.")
    print(f"Loss: {args.loss}")
    print(f"Save dir: {args.save_dir}")

    train_loader = make_train_loader(args)
    net = build_model(args, device)

    criterion_cls = get_loss(args)
    criterion = criterion_cls(args)
    if device.type == "cuda":
        criterion.cuda(0)

    metric_cls = get_metric(args)
    metric = metric_cls(args)

    summary_cls = get_summary(args)
    writer_train = summary_cls(args.save_dir, "train", args, criterion.loss_name, metric.metric_name)

    if args.split_backbone_training:
        optimizer, scheduler = utility.make_optimizer_scheduler_split(args, net)
    else:
        optimizer, scheduler = utility.make_optimizer_scheduler(args, net)

    scaler = GradScaler(enabled=args.opt_level != "O0" and device.type == "cuda")
    for epoch in range(1, args.epochs + 1):
        now = time.strftime("%y%m%d@%H:%M:%S")
        lrs = [group["lr"] for group in optimizer.param_groups]
        print(f"\n=== Epoch {epoch}/{args.epochs} | {now} | lr={lrs} ===")

        train_loss, train_metric = run_epoch(
            train_loader,
            net,
            criterion,
            metric,
            writer_train,
            optimizer,
            scaler,
            device,
            epoch,
            train=True,
            phase_name="Train",
        )

        scheduler.step()
        train_msg = ""
        if train_metric is not None:
            train_msg = ", ".join(
                f"train_{name}={float(train_metric[idx]):.6f}"
                for idx, name in enumerate(metric.metric_name[:2])
            )
        print(f"Epoch {epoch}: train_loss={train_loss:.6f}")
        if train_msg:
            print(train_msg)

        save_checkpoint(args, net, optimizer, scheduler, epoch)
        cleanup_epoch_checkpoints(args.save_dir, keep_latest=2)


if __name__ == "__main__":
    main()
