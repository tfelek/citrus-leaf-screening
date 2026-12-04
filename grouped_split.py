"""Content-based source-grouped partition.

1. Byte-identical files (SHA-256) with conflicting class labels are excluded.
2. Byte-identical files with matching labels are linked.
3. Same-class near-duplicates are linked when the maximum cosine similarity of L2-normalised frozen
   ResNet-50 (IMAGENET1K_V2) embeddings over the original and horizontally flipped view reaches the
   threshold.
Linked images form groups (union-find) that are allocated with StratifiedGroupKFold
(fold 0 = test, fold 1 = validation, remaining folds = training).
"""
import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from utils import load_config


class _ImageDS(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB")), i


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[rj] = ri


@torch.no_grad()
def embeddings(paths, device, batch_size=128):
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    backbone = models.resnet50(weights=weights)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()
    loader = DataLoader(_ImageDS(paths, weights.transforms()), batch_size=batch_size, num_workers=2)
    e = np.zeros((len(paths), 2048), dtype=np.float32)
    e_flip = np.zeros_like(e)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        for x, idx in loader:
            x = x.to(device)
            e[idx.numpy()] = F.normalize(backbone(x), dim=1).float().cpu().numpy()
            e_flip[idx.numpy()] = F.normalize(backbone(torch.flip(x, dims=[3])), dim=1).float().cpu().numpy()
    return e, e_flip


def near_duplicate_pairs(man, e, e_flip, threshold, device):
    pairs = []
    for cls, grp in man.groupby("class_name"):
        idx = grp.index.to_numpy()
        a = torch.from_numpy(e[idx]).to(device)
        af = torch.from_numpy(e_flip[idx]).to(device)
        sim = torch.maximum(a @ a.T, a @ af.T)
        sim.fill_diagonal_(-1.0)
        ii, jj = torch.where(torch.triu(sim, diagonal=1) >= threshold)
        for i, j, s in zip(idx[ii.cpu().numpy()], idx[jj.cpu().numpy()], sim[ii, jj].cpu().numpy()):
            pairs.append((int(i), int(j), float(s), cls))
    return pd.DataFrame(pairs, columns=["i", "j", "cosine_similarity", "class_name"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--manifest", default=None, help="image-level manifest from audit_dataset.py")
    ap.add_argument("--output-dir", default="./outputs_grouped")
    ap.add_argument("--thresholds", type=float, nargs="*", default=[0.99, 0.98, 0.97, 0.96, 0.95],
                    help="also report group statistics for these thresholds")
    args = ap.parse_args()

    cfg = load_config(args.config)
    g = cfg["grouping"]
    src = args.manifest or os.path.join(cfg["output_dir"], "audit", "split_manifest.csv")
    out_audit = os.path.join(args.output_dir, "audit")
    os.makedirs(out_audit, exist_ok=True)
    root = cfg["dataset"]["root_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    man = pd.read_csv(src).rename(columns={"split": "original_split"})
    n_original = len(man)
    conflict_hashes = man.groupby("sha256_hash")["class_name"].nunique().loc[lambda s: s > 1].index
    conflicts = man[man["sha256_hash"].isin(conflict_hashes)]
    conflicts.to_csv(os.path.join(out_audit, "excluded_label_conflicts.csv"), index=False)
    man = man[~man["sha256_hash"].isin(conflict_hashes)].reset_index(drop=True)

    paths = [p if os.path.isabs(p) else os.path.join(root, p) for p in man["image_path"]]
    e, e_flip = embeddings(paths, device)
    candidates = near_duplicate_pairs(man, e, e_flip, min(args.thresholds + [g["cosine_threshold"]]), device)

    def build_groups(threshold):
        uf = UnionFind(len(man))
        exact = 0
        for idx in man.groupby("sha256_hash").groups.values():
            idx = list(idx)
            for j in idx[1:]:
                uf.union(idx[0], j)
                exact += 1
        sub = candidates[candidates["cosine_similarity"] >= threshold]
        for i, j in zip(sub["i"], sub["j"]):
            uf.union(int(i), int(j))
        return np.array([uf.find(i) for i in range(len(man))]), exact, sub

    sensitivity = []
    for t in sorted(set(args.thresholds), reverse=True):
        gid, _, sub = build_groups(t)
        sizes = pd.Series(gid).value_counts()
        sensitivity.append({"threshold": t, "pairs": len(sub), "groups": len(sizes), "max_group_size": int(sizes.max())})
    pd.DataFrame(sensitivity).to_csv(os.path.join(out_audit, "threshold_sensitivity.csv"), index=False)

    gid, exact_links, pairs = build_groups(g["cosine_threshold"])
    man["group_id"] = gid
    pairs = pairs.assign(split_i=man.loc[pairs["i"], "original_split"].to_numpy(),
                         split_j=man.loc[pairs["j"], "original_split"].to_numpy())
    pairs.to_csv(os.path.join(out_audit, "near_duplicate_pairs.csv"), index=False)

    sgkf = StratifiedGroupKFold(n_splits=g["n_splits"], shuffle=True, random_state=g["seed"])
    fold = np.full(len(man), -1)
    for k, (_, te) in enumerate(sgkf.split(man, man["class_idx"], groups=man["group_id"])):
        fold[te] = k
    man["split"] = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))
    assert man.groupby("group_id")["split"].nunique().max() == 1
    assert man.groupby("sha256_hash")["split"].nunique().max() == 1

    man[["image_path", "split", "class_name", "class_idx", "sha256_hash", "group_id", "original_split"]].to_csv(
        os.path.join(out_audit, "split_manifest.csv"), index=False)
    shutil.copy(os.path.join(os.path.dirname(src), "class_to_idx.json"), os.path.join(out_audit, "class_to_idx.json"))

    sizes = man.groupby("group_id").size()
    crossing = pairs[pairs["split_i"] != pairs["split_j"]]
    summary = {
        "images_in_original_manifest": n_original,
        "excluded_label_conflicts": len(conflicts),
        "images_retained": len(man),
        "exact_sha256_links": exact_links,
        "near_duplicate_pairs": len(pairs),
        "near_duplicate_pairs_crossing_original_splits": crossing.apply(
            lambda r: "-".join(sorted([r.split_i, r.split_j])), axis=1).value_counts().to_dict() if len(crossing) else {},
        "groups": int(sizes.size),
        "max_group_size": int(sizes.max()),
        "images_in_multi_image_groups": int(sizes[sizes > 1].sum()),
        "images_in_groups_crossing_original_splits": int(
            man.groupby("group_id")["original_split"].transform("nunique").gt(1).sum()),
        "subset_sizes": man["split"].value_counts().to_dict(),
    }
    json.dump(summary, open(os.path.join(out_audit, "grouping_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print(pd.crosstab(man["class_name"], man["split"], margins=True))


if __name__ == "__main__":
    main()
