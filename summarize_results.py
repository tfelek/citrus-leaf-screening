"""Collects test metrics of all runs: common-seed benchmark and ViT-B/16 mean ± sample SD across seeds."""
import argparse
import glob
import os

import pandas as pd

from utils import load_config, load_json

COLUMNS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_specificity", "cohen_kappa"]


def collect(runs_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*", "seed_*", "test_metrics.json"))):
        run_dir = os.path.dirname(path)
        cfg, m = load_json(os.path.join(run_dir, "config.json")), load_json(path)
        row = {"model": cfg["model_name"], "seed": cfg["seed"], "parameters": cfg.get("parameters")}
        row.update({k: m[k] for k in COLUMNS})
        row["accuracy_wilson_low"], row["accuracy_wilson_high"] = m["accuracy_wilson_95"]
        if "latency" in m:
            row["latency_ms"] = m["latency"]["latency_ms_mean"]
            row["fps"] = m["latency"]["fps"]
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = os.path.join(cfg["output_dir"], "summary")
    os.makedirs(out, exist_ok=True)

    df = collect(os.path.join(cfg["output_dir"], "runs"))
    pct = COLUMNS[:-1]
    df[pct] = df[pct] * 100
    df.to_csv(os.path.join(out, "all_runs.csv"), index=False)

    bench = df[df["seed"] == cfg["training"]["benchmark_seed"]].set_index("model").reindex(cfg["models"]).dropna(how="all")
    bench.to_csv(os.path.join(out, "benchmark_common_seed.csv"))

    vit = df[df["model"] == "vit_b_16"]
    if len(vit) > 1:
        num = vit.drop(columns=["model", "seed"]).select_dtypes("number")
        summary = pd.DataFrame({"mean": num.mean(), "sample_sd": num.std(ddof=1)})
        summary.to_csv(os.path.join(out, "vit_b_16_seeds_mean_sd.csv"))
        print(summary.round(4).to_string())
    print(bench.round(4).to_string())


if __name__ == "__main__":
    main()
