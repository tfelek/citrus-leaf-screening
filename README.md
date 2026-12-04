# Citrus leaf symptom screening with ViT-B/16

[![DOI](https://zenodo.org/badge/github/1483550802.svg)](https://doi.org/10.5281/zenodo.24833824)

Code for the manuscript *Confidence-guided screening of citrus leaf diseases and nutrient deficiencies under field conditions using a vision transformer with offline mobile deployment* (BMC Plant Biology, under review).

The pipeline benchmarks five ImageNet-pretrained torchvision architectures on a nine-class citrus leaf dataset, evaluates ViT-B/16 across three training seeds, applies a confidence-gated decision pathway (primary model, three-seed ensemble, expert referral), re-evaluates ViT-B/16 on a content-based source-grouped partition, and exports the primary checkpoint to ONNX for offline mobile inference.

## Data

The images are available from the corresponding author on reasonable request. The scripts expect

```
data/
  train/<class>/*.jpg
  val/<class>/*.jpg
  test/<class>/*.jpg
```

with the class folders `Anthracnose, Greening_Leaf (HLB-like), Healthy_Leaf, canker, curl, fe, mg, mn, zn`. Classes, paths and all hyperparameters are set in `config.yaml`; other datasets can be used by editing the class list.

## Installation

```
pip install -r requirements.txt
```

## Workflow

| Step | Command | Manuscript |
|---|---|---|
| Image-level manifest and duplicate report | `python audit_dataset.py` | Section 2.2 |
| Common-seed benchmark (seed 42) and ViT-B/16 seeds 42, 123, 2026 | `python train.py --model all` | Sections 2.3–2.6, Tables 2–3 |
| Benchmark and seed summary (mean ± sample SD) | `python summarize_results.py` | Tables 2–3 |
| Validation probabilities of the three ViT-B/16 seeds | `python export_val_predictions.py` | Section 2.7 |
| Confidence-gated pathway, threshold sensitivity, single-model warning rule, NLL/Brier/ECE | `python selective_prediction.py` | Sections 2.7, 2.8, 3.4, 3.6; Tables 4, S5, S9 |
| Computational indicators | `python model_complexity.py` | Table S10 |
| Attention rollout of the primary checkpoint | `python attention_rollout.py` | Figure S1 |
| ONNX export (FP32, opset 17) and conversion check | `python export_onnx.py` | Sections 2.8, 3.6 |
| Source-grouped partition | `python grouped_split.py` | Sections 2.2, 3.7 |
| ViT-B/16 on the source-grouped partition | `python train.py --model vit_b_16 --seeds 2026 --manifest outputs_grouped/audit/split_manifest.csv --output-dir outputs_grouped` | Section 3.7 |
| Validation predictions of the grouped run | `python evaluate.py --run-dir outputs_grouped/runs/vit_b_16/seed_2026 --manifest outputs_grouped/audit/split_manifest.csv --split val` | Section 3.7 |

Training uses gradient accumulation when `physical_batch_size` is smaller than `effective_batch_size` (for example `--physical-batch-size 64` on GPUs with less memory gives four accumulation steps and an effective batch size of 256).

Validation probabilities for the confidence-gated analysis are exported with torchvision/PIL preprocessing (`export_val_predictions.py`), as described in Section 2.7; training, checkpoint selection and test evaluation use the Albumentations pipeline in `datasets.py`.

The partition manifest and image-level predictions of the source-grouped evaluation are provided as Additional file 4 of the article. The group allocation depends on the row order of the input manifest; the exact partition used in the article is the one in Additional file 4.

## Citation

Please cite the article when using this code. Code archive: https://doi.org/10.5281/zenodo.24833825 (version 1.0.0).
