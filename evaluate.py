"""Evaluates a selected checkpoint once on a manifest subset; optionally benchmarks GPU latency."""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from datasets import CitrusDataset, get_eval_transforms
from metrics import bootstrap_ci, compute_metrics, wilson_interval
from models import create_model
from utils import load_config, load_json, save_json


@torch.no_grad()
def predict(model, loader, device):
    probs, targets, paths = [], [], []
    for x, y, p in loader:
        probs.append(torch.softmax(model(x.to(device, non_blocking=True)), dim=1).cpu().numpy())
        targets.extend(y.numpy())
        paths.extend(p)
    return np.concatenate(probs), np.array(targets), paths


def predictions_frame(paths, y_true, probs, class_names, root=None):
    y_pred = probs.argmax(1)
    rel = [os.path.relpath(p, root).replace(os.sep, "/") if root else p for p in paths]
    df = pd.DataFrame({"image_path": rel, "true_class": [class_names[i] for i in y_true], "true_index": y_true,
                       "predicted_class": [class_names[i] for i in y_pred], "predicted_index": y_pred,
                       "confidence": probs.max(1), "correct": y_true == y_pred})
    for i, name in enumerate(class_names):
        df[f"prob_{name}"] = probs[:, i]
    return df


@torch.no_grad()
def benchmark_latency(model, device, image_size=224, warmup=50, iters=200):
    model.eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        model(x)
        sync()
    times = []
    for _ in range(iters):
        sync()
        t0 = time.perf_counter()
        model(x)
        sync()
        times.append((time.perf_counter() - t0) * 1000.0)
    t = np.array(times)
    return {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "latency_ms_mean": float(t.mean()), "latency_ms_sd": float(t.std(ddof=1)),
            "latency_ms_median": float(np.median(t)), "latency_ms_p95": float(np.percentile(t, 95)),
            "fps": float(1000.0 / t.mean())}


def evaluate_checkpoint(run_dir, cfg, manifest_path, class_map_path, split="test", benchmark=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_cfg = load_json(os.path.join(run_dir, "config.json"))
    class_names = list(load_json(class_map_path))
    root = cfg["dataset"]["root_dir"]

    df = pd.read_csv(manifest_path)
    df = df[df["split"] == split].reset_index(drop=True)
    paths = [p if os.path.isabs(p) else os.path.join(root, p) for p in df["image_path"]]
    ds = CitrusDataset(paths, df["class_idx"].tolist(), get_eval_transforms(cfg["dataset"]["image_size"]))
    loader = DataLoader(ds, batch_size=cfg["training"]["physical_batch_size"], shuffle=False,
                        num_workers=cfg["training"]["num_workers"], pin_memory=True)

    model, _ = create_model(run_cfg["model_name"], len(class_names), pretrained=False)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best_checkpoint.pth"), map_location=device))
    model = model.to(device).eval()

    probs, y_true, used = predict(model, loader, device)
    y_pred = probs.argmax(1)
    preds = predictions_frame(used, y_true, probs, class_names, root)
    preds.to_csv(os.path.join(run_dir, f"{split}_predictions.csv"), index=False)

    m = compute_metrics(y_true, y_pred, class_names)
    correct = int((y_true == y_pred).sum())
    m["accuracy_wilson_95"] = wilson_interval(correct, len(y_true))
    b = cfg["bootstrap"]
    m["bootstrap_95"] = bootstrap_ci(y_true, y_pred, b["iterations"], b["confidence_level"], b["seed"])
    if benchmark:
        bm = cfg["benchmark"]
        m["latency"] = benchmark_latency(model, device, cfg["dataset"]["image_size"],
                                         bm["warmup_iterations"], bm["eval_iterations"])
    save_json(m, os.path.join(run_dir, f"{split}_metrics.json"))
    pd.DataFrame(m["confusion_matrix"], index=class_names, columns=class_names).to_csv(
        os.path.join(run_dir, f"{split}_confusion_matrix.csv"))
    print(f"{run_cfg['model_name']} seed {run_cfg['seed']} {split}: accuracy {100 * m['accuracy']:.2f}%, "
          f"macro-F1 {100 * m['macro_f1']:.2f}%")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    manifest = args.manifest or os.path.join(cfg["output_dir"], "audit", "split_manifest.csv")
    evaluate_checkpoint(args.run_dir, cfg, manifest, os.path.join(os.path.dirname(manifest), "class_to_idx.json"),
                        args.split, args.benchmark)
