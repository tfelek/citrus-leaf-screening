"""Post-hoc attention rollout (Abnar and Zuidema, 2020) for the primary ViT-B/16 checkpoint.

Selects one correctly classified test image per class and all misclassified test images, recomputes the
probabilities, verifies them against the prediction file, and draws input/overlay panels.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from datasets import get_eval_transforms, read_rgb
from models import create_model
from utils import load_config, load_json

DISPLAY = {"Anthracnose": "Anthracnose", "Greening_Leaf": "HLB-like symptoms", "Healthy_Leaf": "Healthy leaf",
           "canker": "Citrus canker", "curl": "Leaf curl", "fe": "Iron deficiency", "mg": "Magnesium deficiency",
           "mn": "Manganese deficiency", "zn": "Zinc deficiency"}


def select_cases(pred: pd.DataFrame, class_names):
    key = lambda s: hashlib.sha256(s.encode()).hexdigest()
    chosen = []
    for name in class_names:
        pool = pred[(pred["true_class"] == name) & pred["correct"]]
        if len(pool):
            chosen.append(pool.loc[pool["image_path"].map(key).idxmin()].to_dict() | {"group": "correct"})
    errors = pred[~pred["correct"]]
    for _, r in errors.loc[errors["image_path"].map(key).sort_values().index].iterrows():
        chosen.append(r.to_dict() | {"group": "error"})
    return chosen


def rollout(layers):
    joint = np.eye(layers[0].shape[-1])
    for heads in layers:
        a = heads[0].astype(np.float64).mean(axis=0) + np.eye(heads.shape[-1])
        a /= a.sum(axis=-1, keepdims=True)
        joint = a @ joint
    side = int(math.sqrt(joint.shape[0] - 1))
    return joint[0, 1:].reshape(side, side)


class CaptureAttention:
    def __init__(self, model):
        self.model, self.layers, self.originals = model, [], []

    def __enter__(self):
        for block in self.model.encoder.layers:
            module, original = block.self_attention, block.self_attention.forward

            def wrapped(*args, _original=original, **kwargs):
                kwargs.update(need_weights=True, average_attn_weights=False)
                out, weights = _original(*args, **kwargs)
                self.layers.append(weights.detach().float().cpu().numpy())
                return out, weights

            module.forward = wrapped
            self.originals.append((module, original))
        return self

    def __exit__(self, *exc):
        for module, original in self.originals:
            module.forward = original


def draw_panel(cases, path):
    if not cases:
        return
    cols = min(3, len(cases))
    rows = math.ceil(len(cases) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (rgb, mask, caption) in zip(axes.flat, cases):
        overlay = 0.6 * rgb / 255.0 + 0.4 * plt.get_cmap("inferno")(mask)[..., :3]
        ax.imshow(np.concatenate([rgb / 255.0, np.ones((rgb.shape[0], 5, 3)), overlay], axis=1))
        ax.set_title(caption, fontsize=9)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = cfg["selective"]["primary_seed"]
    run_dir = args.run_dir or os.path.join(cfg["output_dir"], "runs", "vit_b_16", f"seed_{seed}")
    out = Path(args.output or os.path.join(cfg["output_dir"], "attention_rollout"))
    out.mkdir(parents=True, exist_ok=True)
    class_names = list(load_json(os.path.join(cfg["output_dir"], "audit", "class_to_idx.json")))
    size = cfg["dataset"]["image_size"]
    root = cfg["dataset"]["root_dir"]

    pred = pd.read_csv(os.path.join(run_dir, "test_predictions.csv"))
    cases = select_cases(pred, class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = create_model("vit_b_16", len(class_names), pretrained=False)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best_checkpoint.pth"), map_location="cpu"))
    model = model.float().to(device).eval()
    transform = get_eval_transforms(size)

    panels, records = {"correct": [], "error": []}, []
    for i, row in enumerate(cases, 1):
        path = row["image_path"] if os.path.isabs(row["image_path"]) else os.path.join(root, row["image_path"])
        rgb = read_rgb(path)
        x = transform(image=rgb)["image"].unsqueeze(0).to(device)
        with torch.no_grad(), CaptureAttention(model) as captured:
            prob = model(x).softmax(1).cpu().numpy()[0]
        ref = np.array([row[f"prob_{c}"] for c in class_names], dtype=float)
        ref /= ref.sum()
        idx = int(prob.argmax())
        if idx != int(row["predicted_index"]) or np.abs(prob - ref).max() > 5e-4:
            raise RuntimeError(f"Prediction mismatch for {path}; check checkpoint and preprocessing.")
        raw = rollout(captured.layers)
        mask = (raw - raw.min()) / max(raw.max() - raw.min(), 1e-12)
        mask = cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
        resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
        caption = (f"Reference: {DISPLAY[row['true_class']]}\n"
                   f"Prediction: {DISPLAY[class_names[idx]]} ({100 * prob[idx]:.2f}%)")
        panels[row["group"]].append((resized, mask, caption))
        np.save(out / f"{i:02d}_{row['group']}_raw.npy", raw)
        records.append({"case": i, "group": row["group"], "image_path": row["image_path"],
                        "true_class": row["true_class"], "predicted_class": class_names[idx],
                        "confidence": float(prob[idx])})

    draw_panel(panels["correct"], out / "figure_correct_classes")
    draw_panel(panels["error"], out / "figure_errors")
    pd.DataFrame(records).to_csv(out / "cases.csv", index=False)
    (out / "metadata.json").write_text(json.dumps({
        "method": "mean over heads; identity added; row-normalised; composed over 12 encoder blocks; CLS to patches",
        "display": "per-image min-max; bilinear upsampling; inferno colour map; overlay alpha 0.4",
        "interpretation": "post-hoc token connectivity, not a class-specific or causal attribution"}, indent=2))


if __name__ == "__main__":
    main()
