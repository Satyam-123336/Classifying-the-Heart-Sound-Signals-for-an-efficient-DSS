---
title: Heart Health DSS - BAFI HHO Ensemble
emoji: "🫀"
colorFrom: blue
colorTo: red
sdk: docker
app_file: app.py
pinned: false
---

# Heart Health DSS - Hugging Face Space API (BAFI + HHO v2.0)

A production-ready FastAPI service for automated heart health detection using **Biometric Audio Feature Integration (BAFI)**, dual-CNN deep feature fusion (**VGG19 + MobileNetV2**), **Harris Hawks Optimization (HHO)** feature selection, and a 4-classifier probability-weighted ensemble.

## 🎯 Model Summary

**Architecture**: BAFI input representation + VGG19 & MobileNetV2 Global-Average-Pooled fusion (1,792-d) + HHO feature selection (512-d) + Accuracy⁴ Soft-Weighted Ensemble

**Base Models** (4 classifiers):
- Support Vector Machine (SVM) with RBF kernel (`C=10.0`, `class_weight='balanced'`)
- Gradient Boosting Classifier (`n_estimators=300`, `lr=0.05`, balanced sample weights)
- Histogram Gradient Boosting Classifier (`max_iter=400`, `lr=0.05`, balanced sample weights)
- Random Forest Classifier (`n_estimators=500`, `class_weight='balanced_subsample'`)

**Feature Extraction & Selection**:
- **Backbones**: VGG19 (512-d GAP) + MobileNetV2 (1,280-d GAP) -> 1,792-dimensional fused features
- **Variance Pre-filter**: 1,792 -> 1,792 (capped at `PRE_FILTER_K = 4096`)
- **Harris Hawks Optimization (HHO)**: 10 hawks, 25 iterations -> **512 optimal features**

**Finalized Performance (Proposed BAFI — 10-Fold Stratified CV)**:
- **Ensemble Accuracy**: 96.40%
- **Sensitivity (Recall)**: 95.17%
- **Specificity**: 97.04%
- **Precision**: 94.35%
- **F1-Score**: 94.76%
- **AUC-ROC**: 0.9902

### Cross-Modality Ablation Comparison (Weighted Ensemble)
| Input Representation | Accuracy | Precision | Sensitivity | Specificity | F1-Score | AUC-ROC |
|---|---|---|---|---|---|---|
| Chroma-2022 (Chromagram only) | 95.60% | 92.64% | 94.66% | 96.09% | 93.64% | 0.9888 |
| Stacked-Melspectro (Mel-Spectro only) | 96.01% | 93.74% | 94.64% | 96.72% | 94.19% | 0.9901 |
| **Stacked-Images (Proposed BAFI)** | **96.40%** | **94.35%** | **95.17%** | **97.04%** | **94.76%** | **0.9902** |

### Ensemble Weights (`accuracy^4`, normalised)
| Classifier | Weight |
|---|---|
| Support Vector Machine (SVM) | 0.2596 |
| Gradient Boosting (GB) | 0.1229 |
| Histogram Gradient Boosting (HGB) | 0.2892 |
| Random Forest (RF) | 0.3284 |

## 🚀 Quick Start

### Deployed Artifacts Structure
```
artifacts/
├── saved_models/
│   ├── svm.pkl
│   ├── gradient_boosting.pkl
│   ├── histogram_gradient_boosting.pkl
│   └── random_forest.pkl
└── results/
    ├── ensemble_weights.json
    ├── hho_selected_indices.npy
    ├── hho_prefilter_indices.npy
    ├── features_raw.npy
    ├── features_prefiltered.npy
    ├── features_selected.npy
    └── labels.npy
```

### Test API

```bash
# Health check
curl https://<your-space>.hf.space/health

# Get model info
curl https://<your-space>.hf.space/model-info

# Make prediction (upload audio file)
curl -X POST https://<your-space>.hf.space/predict \
  -F "file=@heartbeat.wav"
```

## 📊 Data & Training

**Dataset**: PhysioNet 2022 Heart Sound Database
- **6,420** unique BAFI (`stacked-images`) images -> **6,360** clean deduplicated labeled images mapped from `physionet_2022.csv` (`6,381` labels)
- Class distribution: Normal = **2,174** (34.18%), Abnormal = **4,186** (65.82%), imbalance ratio `1.93`
- Fused feature matrix: `(6,360, 1,792)` (`VGG19: (6,360, 512)` + `MobileNetV2: (6,360, 1,280)`)
- 10-fold stratified cross-validation with `RANDOM_STATE = 42`
- Soft probability-weighted ensemble (`accuracy^4` normalised weights)
- Clinically calibrated decision boundary (`TN = 4,062`, `FP = 124`, `FN = 105`, `TP = 2,069`)

## 🎛️ API Endpoints

### `GET /health`
Health check and service status (`"build_tag": "bafi-hho-v2.0"`).

### `GET /model-info`
Returns ensemble models, Accuracy⁴ weights, HHO feature count (`512`), and active `decision_threshold`.

### `POST /predict`
Runs preprocessing, dual-CNN feature extraction (VGG19 + MobileNetV2), HHO feature selection (`512` features), and weighted ensemble prediction, returning `label`, `probability_normal`, `probability_abnormal`, `confidence`, `score`, `decision_threshold`, `decision_margin`, `decision_strength`, `explanation`, and `message`.

## 🔧 Deployment Options

### Option 1: HuggingFace Spaces (Docker)
Push `app.py`, `requirements.txt`, `Dockerfile`, `README.md`, and `artifacts/` (tracked via Git LFS `.gitattributes` for `.pkl` / `.npy`).

### Option 2: Docker Container (Local)
```bash
docker build -t heart-dss:bafi-hho-v2.0 .
docker run -p 7860:7860 -v ./artifacts:/app/artifacts heart-dss:bafi-hho-v2.0
```

### Option 3: Manual Python
```bash
pip install -r requirements.txt
python app.py
```

---

**BY SATYAM SAMANTA & DR. KRITI TANEJA**  
**Build**: `bafi-hho-v2.0`  
**Status**: Production Ready ✅
