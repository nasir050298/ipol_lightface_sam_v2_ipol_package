# IPOL Submission Package — LightFace-SAM v2 (Demo)

This package is structured for an IPOL-style submission: **code + demo data + reproducible outputs**.

## What the demo does
- Input: aligned face images (112×112 RGB) and a **pairs file** (`label img1 img2`)
- Output: 256-D L2-normalized embeddings, cosine similarity scores, and a threshold-based verification decision
- It also produces: ROC curve, score histogram, and accuracy-vs-threshold sweep

**Important:** Training is an offline process and is not meant to run inside the IPOL online demo.
The IPOL demo is **inference + verification** only (runs in seconds if the number of pairs is capped).

## Folder layout
- `src/` demo code
- `models/` pretrained checkpoint (`best_lightface_sam_v2.pth`)
- `data/` small demo images + `demo_pairs.txt` (you must create this from your local datasets)
- `results/` demo outputs (plots + JSON)
- `tools/` helper scripts (create a small demo pack)
- `extras/` your training/evaluation scripts (reference only)

## Install
```bash
pip install -r requirements.txt
```

## Create a small demo dataset (recommended)
From your full aligned test pack, create a small subset (e.g., 200 pairs):
```bash
python tools/make_demo_pack.py \
  --ann F:\face_recognition_project\test\aligned_test_pack\lfw_ann.txt \
  --img_dir F:\face_recognition_project\test\aligned_test_pack\lfw_112x112 \
  --out_images data\images \
  --out_pairs data\demo_pairs.txt \
  --max_pairs 200
```

## Run the IPOL demo
```bash
python src/demo.py --pairs data/demo_pairs.txt --img_dir data/images --device cpu --max_pairs 200
```

Outputs are saved into `results/`:
- `demo_roc.png`
- `demo_score_hist.png`
- `demo_threshold_sweep.png`
- `demo_summary.json`

## Parameters (bounds + defaults)
- `--th_min` default `-1.0`, `--th_max` default `1.0` (threshold sweep range)
- `--th_steps` default `400`
- `--max_pairs` default `1000` (cap runtime; use 200–500 for IPOL demo)
- `--device` default `cpu` (use `cuda` if available)

## 20-second requirement (IPOL)
Keep `--max_pairs` small (e.g., 200–1000) and use 112×112 aligned inputs.
Report these restrictions explicitly in your paper.
