"""Exports validation probabilities for the three ViT-B/16 seeds (torchvision/PIL preprocessing)."""
import argparse
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader

from datasets import PILDataset, get_pil_eval_transform
from evaluate import predict, predictions_frame
from models import create_model
from utils import load_config, load_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--model", default="vit_b_16")
    ap.add_argument("--split", default="val")
    args = ap.parse_args()

    cfg = load_config(args.config)
    manifest = args.manifest or os.path.join(cfg["output_dir"], "audit", "split_manifest.csv")
    class_names = list(load_json(os.path.join(os.path.dirname(manifest), "class_to_idx.json")))
    root = cfg["dataset"]["root_dir"]
    df = pd.read_csv(manifest)
    df = df[df["split"] == args.split].reset_index(drop=True)
    paths = [p if os.path.isabs(p) else os.path.join(root, p) for p in df["image_path"]]
    loader = DataLoader(PILDataset(paths, df["class_idx"].tolist(), get_pil_eval_transform(cfg["dataset"]["image_size"])),
                        batch_size=64, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for seed in cfg["training"]["vit_seeds"]:
        run_dir = os.path.join(cfg["output_dir"], "runs", args.model, f"seed_{seed}")
        model, _ = create_model(args.model, len(class_names), pretrained=False)
        model.load_state_dict(torch.load(os.path.join(run_dir, "best_checkpoint.pth"), map_location=device))
        model = model.to(device).eval()
        probs, y_true, used = predict(model, loader, device)
        out = predictions_frame(used, y_true, probs, class_names, root)
        out.to_csv(os.path.join(run_dir, f"{args.split}_predictions_pil.csv"), index=False)
        print(f"seed {seed}: {args.split} accuracy {100 * out['correct'].mean():.2f}%")


if __name__ == "__main__":
    main()
