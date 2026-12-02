# Heart Sound DSS Project - Complete Reference Guide

## Document Purpose (For Paper Writing)

This document is the main technical reference for the end-to-end BAFI + HHO pipeline and data flow.
Use it for Methods, Data Pipeline, and Experimental Setup sections in the research paper.

## Paper Alignment Notes

- Training in `heart_health_dss.py` uses HHO feature selection (no PCA, no AdaBoost).
- Deployment uses `hf-space-repo` (`Satysam-26/Heart-Disease-Detection`), which serves both the React UI and the FastAPI inference API.

## Application Architecture

The deployed app has 3 layers:

1. Frontend (React + Vite)
- Folder: `heartbeat-dss-app/frontend` (also bundled in `hf-space-repo/frontend_dist`)
- User uploads audio and sees prediction cards.

2. Local backend (FastAPI)
- Folder: `heartbeat-dss-app/backend`
- Exposes `/health` and `/predict`.
- Can run in two modes:
  - local model mode (loads `HeartDSSService` via `heartbeat_dss_app_loader.py`)
  - remote proxy mode (forwards requests to Hugging Face Space)

3. Hugging Face Space model API & Web UI (Docker)
- Space package: `hf-space-repo` (`Satysam-26/Heart-Disease-Detection`)
- Renders the 224×224×3 BAFI stacked RGB representation (`Chroma STFT + MFCC Affinity Recurrence + Chroma STFT`), runs dual-CNN + HHO + 4-classifier ensemble inference, and serves `/`, `/health`, `/model-info`, and `/predict`.

## 1) Project Purpose

This project builds a Decision Support System (DSS) for heart health analysis from phonocardiogram (PCG) data.

At a high level, the pipeline does the following:

1. Reads heart sound recordings (`.wav`) from the PhysioNet 2022 training set.
2. Converts each recording into the Proposed BAFI (`stacked-images`) 224×224×3 representation via `chroma-recurrence_plots-mel_sprectro.py` (and supports `stacked-melspectro-images` and `chroma-2022` baselines for ablation).
3. Extracts deep features from images using pre-trained CNN backbones (VGG19 + MobileNetV2 global-average pooling → 1,792 fused features).
4. Selects 512 optimal features via variance pre-filtering + Harris Hawks Optimization (HHO), and trains a 4-model Accuracy⁴ soft-weighted ensemble with 10-fold stratified cross-validation.

---

## 2) Current Workspace Structure (Core Files)

- `training-2022/training-2022/`
  - Original audio files and metadata from the dataset (`physionet_2022.csv`).
- `stacked-images/` (Proposed BAFI), `stacked-melspectro-images/`, `chroma-2022/`
  - Visual time-frequency / BAFI image representations of PCG audio (`6,420` unique images; `6,360` labeled BAFI images: `2,174` Normal / `4,186` Abnormal).
- `chroma-recurrence_plots-mel_sprectro.py`
  - Audio-to-BAFI stacked image generation script (Chroma STFT + MFCC Affinity Recurrence + third channel).
- `heart_health_dss.py`
  - HHO-based supervised training and evaluation pipeline (prioritizes `stacked-images`).
- `main.py`
  - Standalone batch inference runner over saved models.
- `heartbeat_dss_app_loader.py`
  - Helper loader for instantiating `HeartDSSService` from `heartbeat-dss-app/backend`.
- `results/` & `saved_models/`
  - Raw/selected features, HHO indices, ensemble weights, evaluation plots, and persisted `.pkl` models.

---

## 3) End-to-End Data Flow

### Stage A: Audio to BAFI Stacked Image

Script: `chroma-recurrence_plots-mel_sprectro.py`

Input:
- `training-2022/training-2022/*.wav` (loaded at `sr=22050`)

Process:
1. Computes `chroma_stft` (`hop_length=512`), normalizes to `[0, 255]` `uint8`, and resizes to `224×224`.
2. Computes `mfcc` (`n_mfcc=20`, `sr=22050`) and `recurrence_matrix(..., mode='affinity', sym=True)`, normalizes to `[0, 255]` `uint8`, and resizes to `224×224`.
3. Stacks `(chroma, recurrence, chroma)` for BAFI `stacked-images` (or `(chroma, recurrence, mel)` for `stacked-melspectro-images`) and writes `224×224×3` PNGs.

Why this stage matters:
- Combines harmonic pitch structure (Chromagram) and temporal self-similarity dynamics (MFCC Recurrence Plot) into an RGB tensor directly consumable by VGG19 and MobileNetV2.

### Stage B: Supervised DSS (BAFI + HHO Training)

Script: `heart_health_dss.py`

Input:
- `stacked-images/*.png` (Proposed BAFI; falls back to `stacked-melspectro-images/` or `chroma-2022/`)
- `training-2022/training-2022/physionet_2022.csv`

Process:
1. Loads unique images and maps labels from PhysioNet CSV (`6,420` unique images, `6,381` CSV labels → `6,360` labeled BAFI samples: `2,174` Normal, `4,186` Abnormal).
2. Extracts VGG19 (512-d) + MobileNetV2 (1,280-d) GAP features and concatenates (`1,792-d`).
3. Applies variance pre-filtering then Harris Hawks Optimization (HHO: 10 hawks, 25 iterations) to select 512 features.
4. Trains SVM, Gradient Boosting, Histogram Gradient Boosting, and Random Forest with 10-fold stratified CV (AdaBoost removed).
5. Computes `accuracy^4` normalised ensemble weights (`SVM=0.2596, GB=0.1229, HGB=0.2892, RF=0.3284`) and applies clinical probability-threshold calibration.
6. Saves trained `.pkl` models, feature caches, and `ensemble_weights.json`.

### Finalized Results Summary (10-Fold Stratified CV)

| Representation | Ensemble Accuracy | Sensitivity | Specificity | F1-Score | AUC-ROC |
|---|---|---|---|---|---|
| Chroma-2022 | 95.60% | 94.66% | 96.09% | 93.64% | 0.9888 |
| Stacked-Melspectro | 96.01% | 94.64% | 96.72% | 94.19% | 0.9901 |
| **Stacked-Images (Proposed BAFI)** | **96.40%** | **95.17%** | **97.04%** | **94.76%** | **0.9902** |

*(Confusion matrix across `6,360` unique labeled BAFI images: `TN=4,062, FP=124, FN=105, TP=2,069` — Precision `94.35%`, Accuracy `96.40%`, Sensitivity `95.17%`, Specificity `97.04%`, F1-Score `94.76%`, AUC-ROC `0.9902`.)*

Output:
- `results/features_raw.npy`
- `results/features_prefiltered.npy`
- `results/features_selected.npy`
- `results/hho_prefilter_indices.npy`
- `results/hho_selected_indices.npy`
- `results/labels.npy`
- `results/ensemble_weights.json`
- `results/hho_convergence.png`, `results/roc_curves.png`, `results/confusion_matrix.png`, `results/training_*.png`
- `saved_models/*.pkl`

---

## 4) Application Flow (End-to-End)

1. User uploads audio (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`) or a BAFI `.png`/`.jpg` in the React UI (`hf-space-repo` or `heartbeat-dss-app/frontend`).
2. The API receives the file on `/predict` (or `/api/predict`).
3. If audio is uploaded, `render_bafi_to_rgb()` resamples to `22,050 Hz` mono and constructs the `224×224×3` BAFI image `(chroma, recurrence, chroma)`.
4. VGG19 + MobileNetV2 extract `1,792-d` GAP features, `hho_prefilter_indices.npy` + `hho_selected_indices.npy` select `512` features, and the 4-model `accuracy^4` ensemble computes the Normal probability score.
5. The API returns `label`, `probability_normal`, `probability_abnormal`, `confidence`, `score`, `decision_threshold`, `decision_margin`, `decision_strength`, and `explanation`.

---

## 5) Script-by-Script Summary

- **`chroma-recurrence_plots-mel_sprectro.py`**: Generates `224×224×3` stacked time-frequency PNGs from `.wav` files (Chroma STFT + MFCC Affinity Recurrence + third channel), skipping already generated files.
- **`heart_health_dss.py`**: Full supervised training/evaluation pipeline (VGG19 + MobileNetV2 GAP extraction, variance pre-filter + HHO to 512 features, 10-fold stratified CV for SVM, GB, HGB, RF, Accuracy⁴ soft voting, model & metric export). Supports `DSS_RESUME_STAGE=auto|step3b|step4`.
- **`main.py`**: Standalone batch inference runner using saved models and ensemble weights.
- **`heartbeat_dss_app_loader.py`**: Utility loader that imports and instantiates `HeartDSSService` from `heartbeat-dss-app/backend/app/service.py`.

---

## 6) Labels and CSV Policy

Active label source:
- `training-2022/training-2022/physionet_2022.csv`

Label convention used in code:
- Raw labels in CSV are in `{-1, 1}`:
  - `-1 -> 0` (Abnormal)
  - `1 -> 1` (Normal)

---

## 7) Complete Command Reference (Windows PowerShell)

### 7.1) Syntax checks
```powershell
Set-Location "E:\Taneja's Research"
python -m py_compile chroma-recurrence_plots-mel_sprectro.py heart_health_dss.py main.py heartbeat_dss_app_loader.py
```

### 7.2) Generate BAFI stacked images from WAV files
```powershell
Set-Location "E:\Taneja's Research"
python -u chroma-recurrence_plots-mel_sprectro.py
```

### 7.3) Supervised DSS full fresh run
```powershell
Set-Location "E:\Taneja's Research"
Remove-Item Env:DSS_RESUME_STAGE -ErrorAction SilentlyContinue
Remove-Item "results\features_raw.npy","results\features_prefiltered.npy","results\features_selected.npy","results\labels.npy","results\hho_prefilter_indices.npy","results\hho_selected_indices.npy" -ErrorAction SilentlyContinue
python -u heart_health_dss.py
```

### 7.4) Resume modes (`step3b` or `step4`)
```powershell
$env:DSS_RESUME_STAGE = "step4"
python -u heart_health_dss.py
Remove-Item Env:DSS_RESUME_STAGE -ErrorAction SilentlyContinue
```

---

## 8) Expected Runtime Characteristics

- Feature extraction with VGG19 on CPU is the slowest stage early on.
- Training can be long due to 10-fold cross-validation over 4 models and HHO optimization.
- Logs and `tqdm` progress bars indicate active computation, not freezing.

---

**BY SATYAM SAMANTA & DR. KRITI TANEJA**
