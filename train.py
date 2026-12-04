"""Trains one model/seed on a split manifest and evaluates the selected checkpoint on its test subset."""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from datasets import CitrusDataset, get_eval_transforms, get_train_transforms
from evaluate import evaluate_checkpoint
from metrics import compute_metrics
from models import count_parameters, create_model
from samplers import CappedClassAwareSampler
from utils import (load_config, load_json, peak_gpu_memory_mb, save_json, seed_everything, seed_worker,
                   setup_logger)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, accum_steps, max_norm, use_amp):
    model.train()
    total_loss, preds, targets = 0.0, [], []
    optimizer.zero_grad()
    for step, (x, y, _) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss / accum_steps).backward()
        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        total_loss += loss.item() * x.size(0)
        preds.extend(out.argmax(1).cpu().numpy())
        targets.extend(y.cpu().numpy())
    return (total_loss / len(loader.sampler), float(np.mean(np.array(preds) == np.array(targets))),
            float(f1_score(targets, preds, average="macro", zero_division=0)))


@torch.no_grad()
def validate(model, loader, criterion, device, class_names):
    model.eval()
    total_loss, preds, targets = 0.0, [], []
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        total_loss += criterion(out, y).item() * x.size(0)
        preds.extend(out.argmax(1).cpu().numpy())
        targets.extend(y.cpu().numpy())
    return total_loss / len(loader.dataset), compute_metrics(np.array(targets), np.array(preds), class_names)


def train(cfg, manifest_path, class_map_path, model_name, seed, run_dir, logger):
    os.makedirs(run_dir, exist_ok=True)
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg = cfg["training"]

    manifest = pd.read_csv(manifest_path)
    root = cfg["dataset"]["root_dir"]
    resolve = lambda s: [p if os.path.isabs(p) else os.path.join(root, p) for p in s]
    class_to_idx = load_json(class_map_path)
    class_names = list(class_to_idx)
    tr = manifest[manifest["split"] == "train"].reset_index(drop=True)
    va = manifest[manifest["split"] == "val"].reset_index(drop=True)

    train_ds = CitrusDataset(resolve(tr["image_path"]), tr["class_idx"].tolist(), get_train_transforms(cfg))
    val_ds = CitrusDataset(resolve(va["image_path"]), va["class_idx"].tolist(),
                           get_eval_transforms(cfg["dataset"]["image_size"]))
    sampler = CappedClassAwareSampler(tr["class_idx"].tolist(), class_to_idx[cfg["dataset"]["hlb_class"]],
                                      cfg["sampler"]["other_class_target"], seed=seed)

    phys = tcfg["physical_batch_size"]
    accum = max(1, tcfg["effective_batch_size"] // phys)
    g = torch.Generator()
    g.manual_seed(seed)
    loader_kw = dict(batch_size=phys, num_workers=tcfg["num_workers"], worker_init_fn=seed_worker,
                     generator=g, pin_memory=True)
    train_loader = DataLoader(train_ds, sampler=sampler, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    model, weights = create_model(model_name, len(class_names))
    model = model.to(device)
    save_json({"model_name": model_name, "weights": weights, "seed": seed,
               "learning_rate": tcfg["learning_rate"], "physical_batch_size": phys,
               "gradient_accumulation_steps": accum, "effective_batch_size": phys * accum,
               "parameters": count_parameters(model), "manifest": manifest_path},
              os.path.join(run_dir, "config.json"))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    use_amp = tcfg["use_amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    s = tcfg["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=s["mode"], factor=s["factor"],
                                                           patience=s["patience"], min_lr=s["min_lr"])
    es = tcfg["early_stopping"]
    best_f1, best_loss, no_improve, log = -1.0, float("inf"), 0, []

    for epoch in range(tcfg["max_epochs"]):
        t0 = time.time()
        sampler.set_epoch(epoch)
        tr_loss, tr_acc, tr_f1 = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device,
                                                 accum, tcfg["gradient_clipping_max_norm"], use_amp)
        va_loss, vm = validate(model, val_loader, criterion, device, class_names)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(vm["macro_f1"])
        log.append({"epoch": epoch + 1, "learning_rate": lr, "train_loss": tr_loss, "train_accuracy": tr_acc,
                    "train_macro_f1": tr_f1, "val_loss": va_loss, "val_accuracy": vm["accuracy"],
                    "val_macro_f1": vm["macro_f1"], "epoch_time_seconds": round(time.time() - t0, 2),
                    "peak_gpu_memory_mb": peak_gpu_memory_mb(), "train_samples": len(sampler)})
        logger.info(f"{model_name} seed {seed} epoch {epoch + 1}: train loss {tr_loss:.4f}, "
                    f"val loss {va_loss:.4f}, val macro-F1 {vm['macro_f1']:.4f}, lr {lr:.1e}")

        improved = vm["macro_f1"] > best_f1 + es["min_delta"] or (
            abs(vm["macro_f1"] - best_f1) <= es["min_delta"] and va_loss < best_loss)
        if improved:
            best_f1, best_loss, no_improve = vm["macro_f1"], va_loss, 0
            torch.save(model.state_dict(), os.path.join(run_dir, "best_checkpoint.pth"))
        else:
            no_improve += 1
            if no_improve >= es["patience"]:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

    pd.DataFrame(log).to_csv(os.path.join(run_dir, "epoch_log.csv"), index=False)
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", required=True, help="model name or 'all'")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--manifest", default=None, help="defaults to <output_dir>/audit/split_manifest.csv")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--physical-batch-size", type=int, default=None)
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.physical_batch_size:
        cfg["training"]["physical_batch_size"] = args.physical_batch_size
    audit_dir = os.path.join(cfg["output_dir"], "audit")
    manifest = args.manifest or os.path.join(audit_dir, "split_manifest.csv")
    class_map = os.path.join(os.path.dirname(manifest), "class_to_idx.json")
    models = cfg["models"] if args.model == "all" else [args.model]
    logger = setup_logger(os.path.join(cfg["output_dir"], "train.log"))

    for name in models:
        seeds = args.seeds or (cfg["training"]["vit_seeds"] if name == "vit_b_16"
                               else [cfg["training"]["benchmark_seed"]])
        for seed in seeds:
            run_dir = os.path.join(cfg["output_dir"], "runs", name, f"seed_{seed}")
            train(cfg, manifest, class_map, name, seed, run_dir, logger)
            if not args.no_eval:
                evaluate_checkpoint(run_dir, cfg, manifest, class_map, split="test", benchmark=True)


if __name__ == "__main__":
    main()
