"""Exports the primary ViT-B/16 checkpoint to FP32 ONNX (opset 17) and compares outputs with PyTorch."""
import argparse
import os

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from datasets import get_eval_transforms, read_rgb
from models import create_model
from utils import load_config, load_json, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--n-images", type=int, default=15)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg["selective"]["primary_seed"]
    run_dir = args.run_dir or os.path.join(cfg["output_dir"], "runs", "vit_b_16", f"seed_{seed}")
    manifest = args.manifest or os.path.join(cfg["output_dir"], "audit", "split_manifest.csv")
    class_names = list(load_json(os.path.join(os.path.dirname(manifest), "class_to_idx.json")))
    size = cfg["dataset"]["image_size"]
    onnx_path = args.output or os.path.join(run_dir, "citrus_vit_b16_fp32.onnx")

    model, _ = create_model("vit_b_16", len(class_names), pretrained=False)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best_checkpoint.pth"), map_location="cpu"))
    model.eval()
    torch.onnx.export(model, torch.randn(1, 3, size, size), onnx_path, opset_version=17,
                      input_names=["input"], output_names=["logits"], do_constant_folding=True)

    df = pd.read_csv(manifest)
    df = df[df["split"] == "test"].sample(n=args.n_images, random_state=seed)
    root = cfg["dataset"]["root_dir"]
    transform = get_eval_transforms(size)
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    rows = []
    for path in df["image_path"]:
        full = path if os.path.isabs(path) else os.path.join(root, path)
        x = transform(image=read_rgb(full))["image"].unsqueeze(0)
        with torch.no_grad():
            p_torch = torch.softmax(model(x), 1).numpy()[0]
        logits = session.run(None, {"input": x.numpy().astype(np.float32)})[0][0]
        p_onnx = np.exp(logits - logits.max())
        p_onnx /= p_onnx.sum()
        rows.append({"image_path": path, "top1_torch": class_names[p_torch.argmax()],
                     "top1_onnx": class_names[p_onnx.argmax()],
                     "max_abs_probability_difference": float(np.abs(p_torch - p_onnx).max())})

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(run_dir, "onnx_conversion_check.csv"), index=False)
    summary = {"onnx_file": onnx_path, "onnx_size_mb": os.path.getsize(onnx_path) / 2**20,
               "opset": 17, "n_images": len(res),
               "top1_agreement": int((res["top1_torch"] == res["top1_onnx"]).sum()),
               "max_abs_probability_difference": float(res["max_abs_probability_difference"].max())}
    save_json(summary, os.path.join(run_dir, "onnx_conversion_check.json"))
    print(summary)


if __name__ == "__main__":
    main()
