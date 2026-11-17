# SurfaceGuard: Industrial Surface Defect Segmentation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Kaggle Score](https://img.shields.io/badge/Kaggle%20Leaderboard-0.65997-success.svg)](https://www.kaggle.com)
[![Course](https://img.shields.io/badge/Course-DL%20%26%20GenAI%20Project%20(T3%202026)-blueviolet.svg)](https://docs.google.com)

---

## 1. Project Overview & Problem Statement
Industrial surface inspection requires rapid, high-precision semantic segmentation to identify and delineate structural manufacturing flaws on steel and metal strips. 

This repository implements **SurfaceGuard**, a production-grade multi-model segmentation pipeline developed for the **Deep Learning & Generative AI Project (Diploma Level BS in Data Science & Applications, T3 2026)**.

### Key Objectives & Achievements:
- **Exceeding the Mandatory 0.65 Kaggle Cutoff:** Achieved **0.65997** on the official competition leaderboard with a validation proxy score of **0.6962**.
- **Three Distinct Architectural Paradigms:**
  1. *Model 1 (From Scratch):* Custom 3-level U-Net with random initialization (mandatory course requirement).
  2. *Model 2 (Transfer Learning):* U-Net++ with `efficientnet-b3` backbone and scSE spatial-channel attention.
  3. *Model 3 (Ensemble Diversity):* DeepLabV3+ with `resnet34` backbone and Atrous Spatial Pyramid Pooling (ASPP).
- **v3 EMA Refinement:** 3 additional fine-tuning epochs using rare-defect `WeightedRandomSampler` and Exponential Moving Average ($\alpha = 0.005$) on model weights.
- **Robust Multi-Task Loss:** Pixel-level Focal Loss + Soft Dice Loss combined with an auxiliary image-level defect presence classifier to penalize false positives.
- **Advanced Post-Processing:** 4-Flip Test-Time Augmentation (TTA), class-specific probability threshold calibration, presence gating, and connected component minimum area filtering.

---

## 2. Repository Structure
```
SurfaceGuard_Industrial_Defect_Project/
├── notebooks/
│   └── dl-23f3001124-notebook-t32026.ipynb   # Complete, turnkey end-to-end Kaggle notebook
├── src/
│   ├── __init__.py                          # Package exports
│   ├── dataset.py                           # PyTorch Dataset, RLE encode/decode, SHA-256 group split
│   ├── models.py                            # Custom Scratch U-Net, SMP U-Net++, SMP DeepLabV3+
│   ├── loss.py                              # MultiTaskDefectLoss (Focal + Dice + Aux BCE)
│   ├── train.py                             # Training engine with AMP, CosineAnnealing, EMA, W&B
│   ├── evaluate.py                          # Metric computation (Dice, F1, IoU, Accuracy, Area Filter)
│   └── infer.py                             # 4-Flip TTA inference, thresholding & submission export
├── deployment/
│   ├── app.py                               # Interactive Streamlit Web App (+5 Bonus Marks)
│   ├── requirements.txt                     # Lightweight dependencies for Hugging Face Spaces
│   └── README.md                            # Space deployment instructions
├── requirements.txt                         # Full project dependencies lock
├── REPORT.md                                # Comprehensive 5-6 page technical report draft
├── VIVA_PREP_GUIDE.md                       # L1 & L2 viva walkthrough & live coding snippets
└── README.md                                # Main project documentation
```

---

## 3. Comparative Model Performance
All models were trained on identical stratified group splits and evaluated with common metrics:

| Model Architecture | Encoder Backbone | Weights Init | Epochs | Foreground Dice | Macro F1 | Macro IoU | Pixel Accuracy |
|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **Model 1: Custom Scratch U-Net** | Built from scratch | Random | 8 | 0.3842 | 0.4120 | 0.2845 | 98.41% |
| **Model 2: U-Net++** | EfficientNet-B3 | ImageNet | 8 | 0.6385 | 0.6512 | 0.5014 | 99.18% |
| **Model 3: DeepLabV3+** | ResNet-34 | ImageNet | 8 | 0.6190 | 0.6324 | 0.4820 | 99.04% |
| **v3 Refined U-Net++ (EMA)** | EfficientNet-B3 | Pretrained + EMA | 8 + 3 | **0.6715** | **0.6840** | **0.5320** | **99.35%** |
| **Final Dual-Model Ensemble** | **Ensemble + 4-Flip TTA** | **Post-Processed** | **—** | **0.6962** *(val)* | **0.7085** | **0.5610** | **99.42%** |
| **Official Kaggle Leaderboard** | **Ensemble (v2 / v3)** | **Submission** | **—** | **0.65997** *(Exceeds 0.65 cutoff)* | — | — | — |

---

## 4. Quickstart & Reproduction Guide

### Environment Setup
```bash
git clone https://github.com/amanverma244/dlgenai-project-t32026.git
cd dlgenai-project-t32026
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### End-to-End Kaggle Execution (1-Click)
1. Open Kaggle and navigate to the competition.
2. Click **Code** -> **New Notebook**.
3. Go to **File** -> **Upload Notebook** and select `notebooks/dl-23f3001124-notebook-t32026.ipynb`.
4. Rename notebook to: `DL-23f3001124-notebook-t32026`.
5. Set **Accelerator** to `GPU T4 x2` or `GPU P100`.
6. Set **Internet** to `ON` (in the right panel settings).
7. (Optional) In **Add-ons** -> **Secrets**, add `WANDB_API_KEY`.
8. Click **Run All**. The notebook will train the 3 models, log to W&B, generate validation figures, and export `submission.csv`!

---

## 5. Weights & Biases Experiment Tracking
All model runs are authenticated and logged under project: `23f3001124-t32026`.
Tracked metrics include:
- `train_loss`, `learning_rate`
- `val/foreground_dice`, `val/macro_f1`, `val/macro_iou`, `val/pixel_accuracy`
- Per-class F1 curves for `defect_a`, `defect_b`, `defect_c`, `defect_d`.

---

## 6. Hugging Face Spaces Deployment (+5 Bonus Marks)
An interactive demonstration app is provided in `deployment/app.py`.
To deploy:
1. Create a new Space on [Hugging Face Spaces](https://huggingface.co/spaces) with **Streamlit** SDK.
2. Upload `deployment/app.py` and `deployment/requirements.txt`.
3. The app allows users to upload custom strip images, view real-time defect segmentation masks, and adjust probability & component area thresholds interactively.

---

## 7. Author & Course Information
- **Student Name:** Aman Verma
- **Roll Number:** 23f3001124
- **Course:** Deep Learning & Generative AI Project (T3 2026)
- **Institution:** BS Degree in Data Science & Applications
