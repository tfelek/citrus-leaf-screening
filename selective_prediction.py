"""Confidence-gated pathway, threshold sensitivity, single-model warning rule and probability scores."""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from metrics import probability_scores, wilson_interval
from utils import load_config, save_json

PRIMARY_ONLY = [0.50, 0.80, 0.90, 0.95, 0.99, 0.999]
PAIRS = [(0.95, 0.90), (0.99, 0.80), (0.99, 0.90), (0.99, 0.95), (0.999, 0.90)]


def load_split(pattern, seeds):
    frames = {s: pd.read_csv(pattern.format(seed=s)).sort_values("image_path").reset_index(drop=True) for s in seeds}
    ref = frames[seeds[0]]
    for s, f in frames.items():
        if not (f["image_path"].equals(ref["image_path"]) and f["true_index"].equals(ref["true_index"])):
            raise ValueError(f"Seed {s} predictions are not aligned with seed {seeds[0]}.")
        if not (f[[c for c in f.columns if c.startswith("prob_")]].to_numpy().argmax(1) == f["predicted_index"]).all():
            raise ValueError(f"Seed {s}: predicted_index differs from the probability argmax.")
    return frames


def gate(primary, ensemble_probs, t_primary, t_ensemble):
    y = primary["true_index"].to_numpy()
    q = primary["confidence"].to_numpy()
    qe = ensemble_probs.max(1)
    direct = q >= t_primary
    secondary = ~direct & (qe >= t_ensemble) if t_ensemble is not None else np.zeros_like(direct)
    pred = np.where(direct, primary["predicted_index"].to_numpy(), ensemble_probs.argmax(1))
    accepted = direct | secondary
    errors = int(((pred != y) & accepted).sum())
    n_acc = int(accepted.sum())
    return {"t_primary": t_primary, "t_ensemble": t_ensemble, "n": int(len(y)), "direct": int(direct.sum()),
            "secondary": int(secondary.sum()), "referred": int((~accepted).sum()), "accepted_errors": errors,
            "coverage": n_acc / len(y), "selective_risk": errors / n_acc if n_acc else float("nan"),
            "selective_risk_wilson_95": wilson_interval(errors, n_acc)}


def analyse(frames, seeds, primary_seed, cfg):
    s = cfg["selective"]
    prob_cols = [c for c in frames[primary_seed].columns if c.startswith("prob_")]
    primary = frames[primary_seed]
    y = primary["true_index"].to_numpy()
    ens = np.mean([frames[k][prob_cols].to_numpy() for k in seeds], axis=0)

    pathway = gate(primary, ens, s["primary_threshold"], s["ensemble_threshold"])
    sweep = [gate(primary, ens, t, None) for t in PRIMARY_ONLY] + [gate(primary, ens, a, b) for a, b in PAIRS]

    mobile = []
    for t in s["mobile_thresholds"]:
        q = primary["confidence"].to_numpy()
        flagged = q < t
        wrong = primary["predicted_index"].to_numpy() != y
        mobile.append({"warning_threshold": t, "flagged": int(flagged.sum()),
                       "errors_flagged": int((wrong & flagged).sum()),
                       "errors_unflagged": int((wrong & ~flagged).sum()), "unflagged": int((~flagged).sum())})

    scores = {f"seed_{k}": probability_scores(frames[k][prob_cols].to_numpy(), y, s["ece_bins"]) for k in seeds}
    scores["ensemble"] = probability_scores(ens, y, s["ece_bins"])
    macro_f1 = {f"seed_{k}": float(f1_score(y, frames[k]["predicted_index"], average="macro")) for k in seeds}
    return {"pathway": pathway, "sensitivity": sweep, "single_model_warning_rule": mobile,
            "probability_scores": scores, "macro_f1": macro_f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--val", default="{out}/runs/vit_b_16/seed_{{seed}}/val_predictions_pil.csv")
    ap.add_argument("--test", default="{out}/runs/vit_b_16/seed_{{seed}}/test_predictions.csv")
    ap.add_argument("--output", default="{out}/selective")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = cfg["output_dir"]
    seeds = cfg["training"]["vit_seeds"]
    primary_seed = cfg["selective"]["primary_seed"]
    out_dir = args.output.format(out=out)
    os.makedirs(out_dir, exist_ok=True)

    results = {}
    for split, pattern in (("val", args.val), ("test", args.test)):
        results[split] = analyse(load_split(pattern.format(out=out), seeds), seeds, primary_seed, cfg)
        pd.DataFrame(results[split]["sensitivity"]).to_csv(os.path.join(out_dir, f"{split}_threshold_sensitivity.csv"),
                                                           index=False)
        p = results[split]["pathway"]
        print(f"{split}: direct {p['direct']}, secondary {p['secondary']}, referred {p['referred']}, "
              f"coverage {100 * p['coverage']:.2f}%, accepted errors {p['accepted_errors']}, "
              f"Wilson upper {100 * p['selective_risk_wilson_95'][1]:.2f}%")
    best = max(results["val"]["macro_f1"], key=results["val"]["macro_f1"].get)
    results["primary_seed_by_val_macro_f1"] = best
    save_json(results, os.path.join(out_dir, "selective_results.json"))


if __name__ == "__main__":
    main()
