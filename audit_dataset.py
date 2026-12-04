"""Builds the image-level split manifest from data/{train,val,test}/{class}/ and reports duplicates."""
import argparse
import hashlib
import os

import pandas as pd
from PIL import Image
from tqdm import tqdm

from utils import get_environment_info, load_config, save_json, setup_logger

EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def sha256(path: str, block: int = 1 << 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_dataset(cfg: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logger(os.path.join(out_dir, "audit.log"), "audit")
    root = cfg["dataset"]["root_dir"]
    classes = sorted(cfg["dataset"]["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    save_json(class_to_idx, os.path.join(out_dir, "class_to_idx.json"))
    save_json(get_environment_info(), os.path.join(out_dir, "environment.json"))

    rows, corrupt = [], []
    for split in ("train", "val", "test"):
        for cls in classes:
            cls_dir = os.path.join(root, split, cls)
            if not os.path.isdir(cls_dir):
                raise FileNotFoundError(cls_dir)
            for fname in tqdm(sorted(os.listdir(cls_dir)), desc=f"{split}/{cls}", leave=False):
                if not fname.lower().endswith(EXTENSIONS):
                    continue
                path = os.path.join(cls_dir, fname)
                try:
                    with Image.open(path) as im:
                        im.verify()
                    with Image.open(path) as im:
                        width, height = im.size
                except Exception as e:
                    corrupt.append({"path": path, "error": str(e)})
                    continue
                rows.append({"image_path": os.path.relpath(path, root).replace(os.sep, "/"),
                             "split": split, "class_name": cls, "class_idx": class_to_idx[cls],
                             "sha256_hash": sha256(path), "width": width, "height": height})

    manifest = pd.DataFrame(rows)
    manifest_path = os.path.join(out_dir, "split_manifest.csv")
    manifest.to_csv(manifest_path, index=False)

    dup = manifest[manifest.duplicated("sha256_hash", keep=False)].sort_values("sha256_hash")
    cross = dup.groupby("sha256_hash").filter(lambda g: g["split"].nunique() > 1)
    conflict = dup.groupby("sha256_hash").filter(lambda g: g["class_name"].nunique() > 1)
    cross.to_csv(os.path.join(out_dir, "cross_split_identical_files.csv"), index=False)
    conflict.to_csv(os.path.join(out_dir, "identical_files_conflicting_labels.csv"), index=False)
    if corrupt:
        save_json(corrupt, os.path.join(out_dir, "corrupt_files.json"))
    logger.info(f"{len(manifest)} images; {cross['sha256_hash'].nunique()} identical-file hashes across splits; "
                f"{conflict['sha256_hash'].nunique()} with conflicting labels; {len(corrupt)} unreadable")
    print(pd.crosstab(manifest["class_name"], manifest["split"], margins=True))
    return manifest_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    audit_dataset(cfg, os.path.join(cfg["output_dir"], "audit"))
