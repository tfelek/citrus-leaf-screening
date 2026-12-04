"""Parameters, MACs, checkpoint size and peak GPU memory during inference for the benchmark models."""
import argparse
import gc
import glob
import os

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from models import count_parameters, create_model
from utils import load_config


def count_gmacs(model, device, image_size=224):
    try:
        torch.backends.mha.set_fastpath_enabled(False)
    except AttributeError:
        pass
    x = torch.randn(1, 3, image_size, image_size, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(x)
    return counter.get_total_flops() / 2 / 1e9


def peak_memory_mb(name, num_classes, batch_size, image_size=224):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, _ = create_model(name, num_classes, pretrained=False)
    model = model.cuda().eval()
    with torch.no_grad():
        model(torch.randn(batch_size, 3, image_size, image_size, device="cuda"))
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2**20
    del model
    return peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 64])
    args = ap.parse_args()
    cfg = load_config(args.config)
    n_classes = len(cfg["dataset"]["classes"])
    size = cfg["dataset"]["image_size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for name in cfg["models"]:
        model, _ = create_model(name, n_classes, pretrained=False)
        model = model.to(device).eval()
        row = {"model": name, "parameters_m": count_parameters(model) / 1e6,
               "gmacs": count_gmacs(model, device, size)}
        ckpts = sorted(glob.glob(os.path.join(cfg["output_dir"], "runs", name, "seed_*", "best_checkpoint.pth")))
        if ckpts:
            row["checkpoint_mb"] = os.path.getsize(ckpts[0]) / 2**20
        del model
        if device.type == "cuda":
            row["gpu"] = torch.cuda.get_device_name(0)
            for bs in args.batch_sizes:
                row[f"peak_gpu_memory_mb_batch{bs}"] = peak_memory_mb(name, n_classes, bs, size)
        rows.append(row)
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})

    out = os.path.join(cfg["output_dir"], "summary")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "model_complexity.csv"), index=False)


if __name__ == "__main__":
    main()
