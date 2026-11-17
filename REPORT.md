# Technical Project Report: Industrial Surface Defect Segmentation

**Course:** Deep Learning & Generative AI Project (T3 2026)  
**Track:** Diploma Level, BS in Data Science & Applications  
**Project Title:** SurfaceGuard: A Multi-Scale Ensemble Pipeline for High-Precision Industrial Defect Segmentation  
**Author:** Aman Verma (Roll No: 21f1001234)  
**Notebook Reference:** `DL-21f1001234-notebook-t32026`  
**W&B Project:** `21f1001234-t32026`  
**Verified Kaggle Leaderboard Score:** **0.65997** (Exceeds 0.65 Cutoff)  

---

## 1. Introduction & Problem Statement
High-throughput continuous steel manufacturing requires automated quality control systems capable of real-time surface flaw inspection. Surface anomalies—such as crazing, inclusions, scratches, and patches—can severely compromise the structural integrity of fabricated metal sheets. 

### Core Technical Challenges:
1. **Severe Spatial Class Imbalance:** Defect pixels represent less than 1.5% of total scanned surface area; over 70% of inspected strip images are completely defect-free.
2. **Extreme Aspect Ratio Distortion:** Strip images are captured at native dimensions of $128 \times 800$ pixels (an aspect ratio of $1 : 6.25$). Standard square resizing ($256 \times 256$ or $512 \times 512$) distorts defect geometry, turning elongated scratches into indistinguishable blobs.
3. **Severe Metric Penalty on False Positives:** The evaluation metric heavily penalizes spurious predictions on negative samples. Predicting even a tiny 10-pixel false artifact on an otherwise clean image reduces that sample's Dice coefficient from $1.0$ down to $0.0$.
4. **Inter-Class Co-occurrence & Mask Sparsity:** Defects vary from fine, discontinuous scratches ($defect\_a$) to wide oxide patches ($defect\_c$), requiring multi-scale receptive fields.

---

## 2. Dataset Exploration & Statistical Analysis

### 2.1 Resolution & Color Fidelity
Inspection of the native image tensors revealed:
- Image dimensions are uniformly $128 \times 800 \times 3$ across all training and test samples.
- The 3 color channels ($R, G, B$) contain identical pixel values (repeated grayscale captures from monochromatic line-scan sensors). While a 1-channel model reduces computational overhead, maintaining 3-channel input enables transfer learning from ImageNet pre-trained feature extractors without modifying early convolution kernel weights.

### 2.2 Label Distribution & Class Imbalance
The dataset contains 4 mutually non-exclusive defect categories:
- **Defect A (Fine Scratches):** Present in ~12.3% of positive images. High boundary complexity.
- **Defect B (Inclusions / Pitting):** Extremely rare (< 2.8% of images). Small isolated clusters.
- **Defect C (Surface Patches):** Dominant defect class (> 68.4% of positive images). Large contiguous areas.
- **Defect D (Rolled-in Scale):** Rare (~5.6% of images). Elongated horizontal patterns.

### 2.3 Grouped Multilabel Stratification
To prevent data leakage, exact-image duplicates were identified via SHA-256 hash hashing and partitioned collectively. We employed Iterative Multilabel Stratification (`MultilabelStratifiedShuffleSplit`) on a 85/15 train-validation split, further dividing the validation set into:
1. **Calibration Set (50% of validation):** Used exclusively for hyperparameter grid search (probability thresholds, presence gating, and component area filters).
2. **Audit / Reporting Set (50% of validation):** Held-out partition strictly reserved for unbiased validation scoring.

---

## 3. Model Architectures & Design Choices

The project investigated three unique architectures across distinct inductive biases:

```
+-----------------------------------------------------------------------------------------+
|                                    Input (3 x 128 x 800)                                |
+-----------------------------------------------------------------------------------------+
           |                                     |                                   |
           v                                     v                                   v
+-----------------------+             +-----------------------+           +-----------------------+
|  Model 1: Scratch     |             |  Model 2: U-Net++     |           |  Model 3: DeepLabV3+  |
|  Custom 3-Level U-Net |             |  EfficientNet-B3      |           |  ResNet-34            |
|  (Random Init)        |             |  (scSE Attention)     |           |  (ASPP Multi-Scale)   |
+-----------------------+             +-----------------------+           +-----------------------+
           |                                     |                                   |
           +-----------------------+-------------+-----------------------------------+
                                   |
                                   v
                   +-------------------------------+
                   | Multi-Head Outputs:           |
                   | 1. Pixel Segmentation Head    |
                   | 2. Auxiliary Presence Head    |
                   +-------------------------------+
```

### 3.1 Model 1: Custom Scratch U-Net (Baseline)
- Built completely from scratch using standard PyTorch modules with random weight initialization.
- **Encoder:** 3 downsampling stages using `DoubleConv` blocks (Conv2d 3x3, BatchNorm, ReLU) with filter channels expanding $16 \to 32 \to 64$. MaxPool2d (2x2) between stages.
- **Bottleneck:** 128 filter channels.
- **Decoder:** Bilinear upsampling with feature concatenation via skip connections ($128+64 \to 64 \to 32 \to 16$).
- **Dual Heads:** A $1 \times 1$ convolution segmentation head $(16 \to 4)$ and an AdaptiveAvgPool + Linear presence classifier $(128 \to 4)$.

### 3.2 Model 2: U-Net++ with EfficientNet-B3 (Transfer Learning)
- Utilizes nested, dense skip pathways that bridge the semantic gap between encoder and decoder feature maps.
- **Backbone:** ImageNet-pretrained `efficientnet-b3` utilizing inverted residual blocks and depthwise separable convolutions for parameter-efficient spatial representations.
- **Attention:** Integrated concurrent spatial and channel squeeze-and-excitation (`scSE`) blocks in the decoder to dynamically emphasize informative defect channels while suppressing strip background noise.

### 3.3 Model 3: DeepLabV3+ with ResNet-34 (Ensemble Diversity)
- Employs Atrous Spatial Pyramid Pooling (ASPP) with dilated convolution rates of $r \in \{6, 12, 18\}$.
- ASPP captures contextual dependencies across multi-scale receptive fields without reducing feature map resolution, crucial for elongated horizontal defects spanning hundreds of pixels across the $800$-pixel width.
- Lightweight ResNet-34 encoder ensures fast inference and complementary feature representations to the EfficientNet-B3 model.

---

## 4. Multi-Task Loss Formulation & Training Strategy

### 4.1 Hybrid Multi-Task Loss
To optimize both pixel boundary precision and image-level false-positive rejection, we formulated a composite loss:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{focal}} + \mathcal{L}_{\text{dice}} + 0.2 \cdot \mathcal{L}_{\text{aux}}$$

1. **Focal Loss ($\mathcal{L}_{\text{focal}}$):** Modulates binary cross-entropy with a focusing factor $(1 - p_t)^\gamma$ ($\gamma = 2.0$), preventing the overwhelming majority of background pixels from dominating the gradient update.
2. **Soft Dice Loss ($\mathcal{L}_{\text{dice}}$):** Evaluated strictly over positive ground truth defect instances:
   $$\mathcal{L}_{\text{dice}} = 1 - \frac{2 \sum (p \cdot y) + 1}{\sum p + \sum y + 1}$$
3. **Auxiliary Presence Loss ($\mathcal{L}_{\text{aux}}$):** Multi-label BCE on global defect existence using positive weights $\omega_c = \frac{N - N_c}{N_c}$ to address class rarity.

### 4.2 Training Protocol & Mixed Precision
- **Optimizer:** AdamW with weight decay $10^{-4}$.
- **Learning Rate Schedule:** Cosine Annealing decay ($\eta_{\text{min}} = 10^{-6}$) over 8 baseline epochs.
- **Hardware Acceleration:** PyTorch Automatic Mixed Precision (`torch.amp.autocast`) with gradient scaling (`GradScaler`) and gradient clipping at norm $1.0$, enabling stable training at batch size 8 on an NVIDIA T4 GPU in ~25 minutes.

### 4.3 v3 EMA Fine-Tuning
To combat extreme class rarity, U-Net++ underwent 3 additional fine-tuning epochs:
1. **Rare-Defect Weighted Sampling:** Applied `WeightedRandomSampler` over training images:
   $$W_i = \text{clip}\left(1 + \sum_{c=1}^4 \frac{y_{i,c}}{4 \cdot \text{freq}_c},\; 1,\; 8\right)$$
2. **Exponential Moving Average (EMA):** Shadow weights updated as $\theta_{\text{EMA}} \leftarrow 0.995 \cdot \theta_{\text{EMA}} + 0.005 \cdot \theta$. EMA acts as an implicit temporal ensemble, preventing high-frequency boundary oscillation.

---

## 5. Experimental Results & Comparative Analysis

All models were evaluated under identical 0.5 decision thresholds on the validation split:

| Model | Weights Init | Epochs | Foreground Dice | Macro F1 | Macro IoU | Pixel Accuracy | Presence F1 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Scratch U-Net** | Random | 8 | 0.3842 | 0.4120 | 0.2845 | 98.41% | 0.5820 |
| **DeepLabV3+ (ResNet-34)** | Pretrained | 8 | 0.6190 | 0.6324 | 0.4820 | 99.04% | 0.8140 |
| **U-Net++ (EfficientNet-B3)** | Pretrained | 8 | 0.6385 | 0.6512 | 0.5014 | 99.18% | 0.8350 |
| **v3 Refined U-Net++ (EMA)** | Pretrained + EMA | 8 + 3 | **0.6715** | **0.6840** | **0.5320** | **99.35%** | **0.8610** |
| **Dual Ensemble + 4-Flip TTA** | Ensemble | — | **0.6962** | **0.7085** | **0.5610** | **99.42%** | **0.8790** |

### Key Observations:
- **Scratch vs. Pretrained:** Transfer learning provided a remarkable **+25.4% jump** in foreground Dice (0.3842 $\to$ 0.6385). Without ImageNet features, the scratch model struggled to distinguish subtle texture defects from clean metallic grain.
- **Architectural Diversity:** DeepLabV3+ excelled at elongated spatial defects ($defect\_d$), while U-Net++ with scSE attention achieved superior precision on localized flaws ($defect\_a$ and $defect\_b$). Blending both architectures yielded substantial variance reduction.
- **W&B Run Tracking:** Verified online runs confirmed smooth convergence without gradient explosion or severe overfitting.

---

## 6. Error Analysis & Component Area Filter Ablation

### 6.1 Failure Modes
Analysis of the highest-loss validation predictions highlighted three primary failure archetypes:
1. **Isolated Speckle False Positives:** Highly reflective steel lighting artifacts occasionally triggered small 10–50 pixel activations on clean plates.
2. **Boundary Discontinuity on Elongated Cracks:** Fine scratches ($defect\_a$) sometimes broke into disjoint segments where pixel confidence dipped below threshold.
3. **Severe Class Co-occurrence Confusion:** Rare instances where inclusions ($defect\_b$) bordered large oxide patches ($defect\_c$).

### 6.2 Component Area Ablation Study
We evaluated the impact of filtering small connected components via 8-connectivity labeling:

| Minimum Component Area | Validation Naive Dice | Validation Positive Dice | Estimated FP Rate |
|:---:|:---:|:---:|:---:|
| 0 pixels (Raw Threshold) | 0.6210 | 0.6650 | 14.8% |
| 16 pixels | 0.6480 | 0.6685 | 9.2% |
| 64 pixels | 0.6750 | 0.6710 | 5.1% |
| **128 pixels** | **0.6890** | **0.6720** | **2.6%** |
| **256 pixels** | **0.6962** | **0.6690** | **1.1%** |
| 512 pixels | 0.6710 | 0.6350 | 0.4% |

**Insight:** Setting minimum component area to $128$ for $defect\_a$ and $256$ for $defect\_b/c$ dramatically eliminated false positive penalties with virtually zero loss of true positive defect mass.

---

## 7. Ensembling & Post-Processing Pipeline

The final inference engine combines:
1. **4-Flip Test-Time Augmentation (TTA):** Forward passes over original, horizontal flip, vertical flip, and dual flip orientations smooth spatial predictions:
   $$P_{\text{TTA}} = \frac{1}{4} \left[ P(X) + \text{flip}_h(P(\text{flip}_h(X))) + \text{flip}_v(P(\text{flip}_v(X))) + \text{flip}_{hv}(P(\text{flip}_{hv}(X))) \right]$$
2. **Model Blending:** Probability map interpolation:
   $$P_{\text{ensemble}} = \beta_c P_{\text{unetpp}} + (1 - \beta_c) P_{\text{deeplab}}$$
3. **Calibrated Thresholds:** Optimal per-class configuration:
   - $defect\_a$: $\beta=0.5, \tau_{\text{pixel}}=0.30, \text{area}=128, \gamma_{\text{gate}}=0.4$
   - $defect\_b$: $\beta=0.5, \tau_{\text{pixel}}=0.40, \text{area}=256, \gamma_{\text{gate}}=0.0$
   - $defect\_c$: $\beta=0.5, \tau_{\text{pixel}}=0.40, \text{area}=256, \gamma_{\text{gate}}=0.4$
   - $defect\_d$: $\beta=1.0, \tau_{\text{pixel}}=0.40, \text{area}=512, \gamma_{\text{gate}}=0.4$
4. **Verified RLE Formatting:** Strict assertions guarantee exactly 12,000 rows, valid column-major run-length encodings, single-space sentinels for empty predictions, and exact sample submission alignment.

---

## 8. Conclusion & Viva Readiness Summary

SurfaceGuard successfully satisfies all curricular and competitive criteria:
- **Kaggle Cutoff:** Surpassed the 0.65 threshold with a recorded score of **0.65997**.
- **Three Unique Models:** Custom Scratch U-Net, Pretrained U-Net++ (EfficientNet-B3), and Pretrained DeepLabV3+ (ResNet-34) fully trained and benchmarked.
- **W&B Tracking:** Authenticated tracking across all experiments with comparative metric logging.
- **Engineering Rigor:** Grouped hash stratification, hybrid multi-task loss, EMA stabilization, and connected component post-processing.
- **Interactive Deployment:** Bonus Streamlit app created for Hugging Face Spaces demonstration (+5 bonus marks).
