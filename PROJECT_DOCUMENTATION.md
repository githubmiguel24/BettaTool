# BettaFish Project Documentation

**Uncertainty-Aware Neuro-Symbolic Morphometrics for Rule-Based Halfmoon Longfin Betta Fish Assessment**  
*(Group 4, PUP-CCIS)*

This document compiles the system architecture, dataset & split audit, deployed model & calibration settings, benchmark results, prior experiments, and run/verification commands.

---

## 1. System Architecture (Three-Tier Neuro-Symbolic Pipeline)

The application grades a lateral photograph of a male Halfmoon Longfin Betta fish against five International Betta Congress (IBC) form rules and defers ambiguous cases to a human judge instead of forcing unreliable verdicts.

```text
Uploaded Image (RGB)
  ├─► [Gatekeeper] CLIP Zero-Shot Check (openai/clip-vit-base-patch32, min conf 0.70)
  ├─► [Optional Auto-Crop] Fine-Tuned YOLO Fish Detector (backend/models/betta_detector.pt)
  │     └─► 15% padded crop clamped to image bounds (graceful full-image fallback on miss)
  ▼
[Tier 1: Perceptual] 384×384 Letterboxed Crop
  └─► HRNet-W32 (backend/models/betta_hrnet_w32_v4.pt)
        ├── Backbone: HRNet-W32 → 480 × 96 × 96 fused feature map
        ├── Mean Head: 3×3 Conv-BN-ReLU refinement → 2D Heatmap (96×96) + soft-argmax
        ├── Covariance Head: 32-dim keypoint identity embedding + detached Stage-2 features/μ → 13 × (2×2 Σ)
        └── Inference TTA: Aligned Geometric-Mean Horizontal-Flip TTA (+0.75 heatmap px alignment)
  ▼
Affine Inverse Mapping → Original Image Space (13 means μᵢ, 13 covariances Σᵢ)
  ▼
[Tier 2: Analytical] 5 IBC Morphometric Rules + ISO GUM Uncertainty Propagation (k = 2)
  ├── Numerical Jacobian J_c → Combined variance u_c² = J_c Σ_block J_cᵀ → Expanded U = 2·u_c · scale_c
  ├── Predicted keypoint sigma: σ̂_c · tsi_scale_c
  └── Threshold Sensitivity Index (TSI_c): pixel-error tolerance before rule boundary flip
  ▼
[Tier 3: Decisional] Uncertainty-Gated Rule Engine
  └── If σ̂_c < TSI_c → Confident Pass / Confident Fault   |   Else → Defer to Judge
```

### Evaluated IBC Morphometric Rules
1. `caudal-spread-angle`: Tail spread angle between upper and lower caudal tips relative to caudal base.
2. `dorsal-body-ratio`: Dorsal fin length divided by body length (`PASS` if >= threshold).
3. `anal-body-ratio`: Anal fin length divided by body length (`PASS` if >= threshold).
4. `caudal-body-ratio`: Caudal fin length divided by body length (`PASS` if >= threshold).
5. `anal-length-width-ratio`: Anal fin length-to-width proportion (`PASS` if >= threshold).

---

## 2. Dataset & Split Audit

### Inventory (`backend/data/annotations/annotations.json` & `backend/data/splits/`)
- **Total Records:** **1,646** images and **1,654** annotated fish (3 multi-fish images: one with 3 fish, two with 4 fish). All 1,646 files in `backend/data/raw/` exist on disk and have distinct SHA-256 hashes.
- **Frozen Split Allocation (`backend/data/splits/`):** **1,153** train / **246** validation / **247** test images (no overlapping image IDs).
- **Annotations (`backend/data/annotations/annotations.json`):** Contains all 1,654 annotations with the 30 reviewed landmark corrections (12 train, 14 val, 4 test) merged directly in.
- **Calibration & Evaluation Module:** [`backend/training/calibration.py`](backend/training/calibration.py).
- **Keypoint Visibility (21,502 landmarks across `annotations.json`):** 19,178 clear (`v=2`), 2,277 ambiguous (`v=1`), and 47 unlabelled (`v=0/-1`). Ambiguity concentrates at `anal_base_anterior` (824), `peduncle_top` (438), and `anal_base_posterior` (408).

### Derived Ratio Class Counts (`annotations.json`)
| Ratio Criterion | All Pass | All Fault | Missing | Train Pass / Fault | Val Pass / Fault | Test Pass / Fault |
|---|---:|---:|---:|---:|---:|---:|
| Dorsal / body | 1,344 | 298 | 12 | 941 / 209 | 201 / 44 | 202 / 45 |
| Anal / body | 1,538 | 106 | 10 | 1,077 / 74 | 230 / 16 | 231 / 16 |
| Caudal / body | 1,593 | 20 | 41 | 1,114 / 14 | 235 / 3 | 244 / 3 |
| Anal length / width | 1,581 | 72 | 1 | 1,109 / 51 | 236 / 10 | 236 / 11 |

### Audit Verification & Image Groups
- Specimen IDs in the original Roboflow export were generated per annotation (`color_morph=unspecified`, `source=roboflow`).
- Visual similarity review identified **17 related image pairs** recorded in [`analysis/reviewed_image_groups.csv`](analysis/reviewed_image_groups.csv).
- The grouped split (`backend/data/splits/`) keeps **all 17/17 pairs together (0 cross-split leakage)**, places all 3 multi-fish images in training, ensures **100% complete 13/13 keypoints across all 247 test images** (`247/247` across all 5 criteria), and stratifies rare Fault classes across train/val/test (`0` missing points on test).
- All `v4` calibration cross-fitting uses 5-fold group-aware cross-validation grouped by [`analysis/reviewed_image_groups.csv`](analysis/reviewed_image_groups.csv).
- The standalone `mfld-net/` trainer uses its published whole-image `224×224` input schema; aligned predictions on the exact same clean split live in `backend/data/mfld_predictions/` and `backend/training/runs/mfld_best.pt` (`backend/training/mfld_full_comparison.py` / `export_mfld_benchmark.py`).

---

## 3. Deployed Model (`betta_hrnet_w32_v4.pt`) & Configuration

### Architecture & Training Protocol
- **Backbone:** `hrnet_w32` (timm) outputting `480 × 96 × 96` features (`input_size=384`, `heatmap_size=96`, stride `4`).
- **Mean Head (`refine_heatmap_head=True`):** Adds a lightweight `3×3 Conv-BN-ReLU` refinement block inside the 2D heatmap head + differentiable `soft_argmax`.
- **Covariance Head (`keypoint_embedding_dim=32`, `detach_features_for_covariance=True`, `detach_mu_for_covariance=True`):** Predicts a `2×2` covariance matrix Σ per keypoint while strictly detaching both predicted coordinates and backbone features in Stage 2 so NLL optimization cannot degrade keypoint localization.
- **Stage 1 (50 epochs):** Deterministic Heatmap KL Loss (`sigma=1.5` px isotropic target, `1.5×` loss weight on the 5 fin landmarks `[4, 7, 8, 9, 12]`) + `0.1×` Coordinate L1; Covariance Head frozen; `CoarseDropout` disabled (`0.0`) to avoid hiding thin transparent fin tips; slight scale/translate detector-box jitter (`scale=[0.82, 1.18]`, `translate=0.07`).
- **Stage 2 (20 epochs):** Low-LR Heatmap KL + L1 anchor keeps keypoints sharp while Gaussian NLL (`beta=0.5` train, `beta=0.0` val selection) trains Covariance Head only (EMA `decay=0.998`, seed `42`).
- **Training Script & Config:** [`backend/training/train_hrnet.py`](backend/training/train_hrnet.py) with [`backend/training/configs/hrnet_w32.yaml`](backend/training/configs/hrnet_w32.yaml).

### Active Backend Settings ([`backend/app/core/config.py`](backend/app/core/config.py))
| Setting | Active Value | Purpose |
|---|---|---|
| `model_checkpoint_path` | `"models/betta_hrnet_w32_v4.pt"` | Deployed HRNet-W32 v4 checkpoint |
| `detector_checkpoint_path` | `"models/betta_detector.pt"` | Fine-tuned YOLOv8 fish detector weights (5.48 MB) |
| `detector_enabled` | `True` | Auto-crops uploaded images (+15% fin-preserving padding) before HRNet |
| `detector_conf_threshold` / `iou` | `0.10` / `0.70` | High-recall single-fish box selection (highest-confidence box if multiple) |
| `use_flip_tta` | `True` | Geometric-mean Horizontal-Flip TTA with `+0.75` heatmap px alignment |
| `mfld_checkpoint_path` | `"training/runs/mfld_best.pt"` | Optional comparison tab model |

### Calibrated Uncertainty Scales ([`backend/training/configs/hrnet_w32.yaml`](backend/training/configs/hrnet_w32.yaml))
Fitted via 5-fold image-grouped cross-fitting on all 5 criteria on the clean validation split for `betta_hrnet_w32_v4.pt` (`use_flip_tta=True`, `k=2`):
- `caudal-spread-angle`: `5.128641`
- `dorsal-body-ratio`: `4.066100`
- `anal-body-ratio`: `3.001922`
- `caudal-body-ratio`: `1.938232`
- `anal-length-width-ratio`: `2.444115`

*(If `use_flip_tta` is switched to `False`, update `measurement_factor` scales to `[6.022367, 4.213258, 3.025715, 2.183028, 2.472796]` per [`analysis/results/v4_clean_247_summary.json`](analysis/results/v4_clean_247_summary.json).)*

---

## 4. Verified Calibrated Benchmark Results

All numbers below compare **calibrated models** on the clean, zero-leakage **247 / 247** held-out test set (`1,235` total criterion evaluations = `5 × 247`, `3,211` visible keypoints).

*(Source: [`analysis/results/v4_clean_247_summary.json`](analysis/results/v4_clean_247_summary.json))*

| Model / Mode | Overall RMSE ↓ | Fin-5 RMSE ↓ | Mean Err ↓ | PCK@0.05 ↑ | 4-Ratio Macro F1 ↑ | 4-Ratio Pooled F1 ↑ | 5-Rule Forced Acc ↑ | Calibrated Gated Decided (Errors) | Emp. 95% Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Retrained MFLD-Net (whole 224×224)** | 119.65 px | 152.89 px | 52.47 px | 47.34% | 0.2427 | 0.3495 | 89.15% | - (no deferral) | - |
| **Deployed `HRNet-W32 v4` + Flip TTA OFF** | 30.28 px | 47.54 px | 14.63 px | 78.95% | 0.7392 | 0.6875 | - | 858 / 1,235 (69.5%, 6 err) | - |
| **Deployed `HRNet-W32 v4` + Flip TTA ON** | **30.09 px** | **47.30 px** | **14.26 px** | **79.76%** | **0.7392** | **0.7132** | **97.00%** | **881 / 1,235 (71.3%, 4 err, 0 FP)** | **95.63%** |

- **Win rate vs MFLD-Net:** **99.19%** (`245 / 247` test images).
- **Holm–Bonferroni McNemar's test (`N = 247` per criterion):** `dorsal-body-ratio` (`p_holm = 3.64e-5`), `anal-body-ratio` (`p_holm = 7.01e-6`), `caudal-body-ratio` (`p_holm = 4.58e-5`), `anal-length-width-ratio` (`p_holm = 6.10e-5`), and `caudal-spread-angle` (`p_holm = 1.0`, `247/247` agreement).

---

## 5. Record of Ruled-Out / Unimplemented Experiments

These approaches were tested and intentionally **not** deployed in production (scripts removed during cleanup so the codebase stays clean):

| Experiment | Outcome & Why Not Deployed |
|---|---|
| **Pretrained OWLv2 Zero-Shot Detector** | Tested on 246 val images ([`detector_comparison.json`](analysis/results/detector_comparison.json)): 42.11 px RMSE, ~620 MB weights, reflection confusion, 7 fin cutoffs. Replaced by fine-tuned 5.5 MB YOLO (25.96 px RMSE on prior HRNet, 100% test recall). |
| **CoarseDropout Augmentation (30%)** | Occluded thin transparent fin tips during training; disabled (`0.0`) in `v4`. |
| **Anisotropic Fin Heatmaps + Teacher Trim (`v3_run` / Fin Ablations)** | Over-smoothed or drifted on fin tips; replaced by crisp isotropic `sigma=1.5` px targets with `1.5×` fin weighting and no trimming. |
| **HRNet-W48 + SimCC 1D + Student-t NLL** | Achieved strong test accuracy (32.36 px RMSE, 48.09 px Fin RMSE, 0.6471 Macro F1, 966/1,230 gated), but changed 3 frozen thesis diagram blocks (W48 vs W32, SimCC vs 2D Heatmap, Student-t vs Gaussian NLL), so not deployed. |
| **Frozen-Stage-2 Covariance Refit** | Refitting only `CovarianceHead` on frozen Stage-1 weights scored lower Forced Macro F1 (`0.6175` vs `0.6314`) and lower gated coverage (`69.5%` vs `72.8%`) than Kaggle `seed42`. |
| **Criterion Imbalance Oversampling & Ratio-Loss Fine-Tuning** | Did not produce a robust generalization gain over Stage 1/2 `HRNet-W32 v4`. |

---

## 6. How to Run & Verify

### Start Backend & Frontend (from `backend/` and `frontend/`)
```powershell
# Backend API (from c:\Users\Miguel\Desktop\BettaTool\bettafish\backend)
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000

# Frontend UI (from c:\Users\Miguel\Desktop\BettaTool\bettafish\frontend)
npm run dev
```

### Run Unit Tests
```powershell
# Consolidated detector, HRNet v4, Flip-TTA, and calibration/gating tests (from backend/)
..\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

### Regenerate MFLD Benchmark & Confusion Matrices
Held-out test and validation predictions for `v4` (`247/247`) are stored at [`backend/training/runs/v4_run/eval_test/predictions.npz`](backend/training/runs/v4_run/eval_test/predictions.npz) and [`backend/training/runs/v4_run/eval_val/predictions.npz`](backend/training/runs/v4_run/eval_val/predictions.npz).

```powershell
# From backend/
..\.venv\Scripts\python.exe -m training.export_mfld_benchmark
..\.venv\Scripts\python.exe -m training.mfld_full_comparison
$env:PYTHONPATH=".."; ..\.venv\Scripts\python.exe ..\analysis\make_confusion_matrix.py
$env:PYTHONPATH=".."; ..\.venv\Scripts\python.exe ..\analysis\make_confusion_matrix_mfld.py
```
