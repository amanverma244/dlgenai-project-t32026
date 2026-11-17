# Viva Preparation Guide & Live Coding Cheatsheet
### DL & Generative AI Course Project (T3 2026)

This guide prepares you for both **L1 (Internal Faculty)** and **L2 (Industry Professional)** viva examinations.

---

## Part 1: High-Frequency Viva Questions & Concise Model Answers

### Q1: What is the core problem and why is standard semantic segmentation difficult here?
**Answer:**  
"The task is semantic segmentation of four industrial defect types on steel strip images of resolution $128 \times 800$. It is uniquely challenging due to:
1. **Extreme class imbalance:** Defect pixels occupy less than 1.5% of total pixel mass, and over 70% of strip images are clean.
2. **Aspect ratio distortion:** The $1 : 6.25$ aspect ratio makes standard square resizing detrimental, so we train directly on the native $128 \times 800$ resolution.
3. **Severe false-positive penalty in Dice:** Predicting even small 10-pixel artifact specks on a clean plate reduces that sample's Dice score to 0.0."

### Q2: Walk me through your three distinct models. Why did you choose them?
**Answer:**  
"As required by the course guidelines, I evaluated three distinct architectures:
1. **Model 1 (From Scratch):** A custom 3-level U-Net with randomly initialized weights, DoubleConv blocks ($16 \to 32 \to 64 \to 128$), bilinear upsampling, and skip connections. This served as our controlled baseline (Foreground Dice: ~0.384).
2. **Model 2 (Transfer Learning):** U-Net++ with an ImageNet-pretrained `efficientnet-b3` backbone and `scSE` (spatial and channel squeeze-and-excitation) attention in the decoder. The dense nested skip connections bridge the semantic gap between feature levels.
3. **Model 3 (Architecture Diversity):** DeepLabV3+ with a `resnet34` backbone. Unlike U-Net++, DeepLabV3+ uses Atrous Spatial Pyramid Pooling (ASPP) with dilated convolutions to capture multi-scale context without resolution loss—ideal for long horizontal defects."

### Q3: How did you formulate your loss function and why not standard BCE?
**Answer:**  
"Standard BCE suffers from background dominance because >98% of pixels are non-defect. We designed a multi-task loss:
$$\mathcal{L} = \mathcal{L}_{\text{focal}} + \mathcal{L}_{\text{dice}} + 0.2 \cdot \mathcal{L}_{\text{aux}}$$
- **Focal Loss:** Uses $(1 - p_t)^2 \cdot \text{BCE}$ to down-weight easy background pixels and focus on hard boundary pixels.
- **Soft Dice Loss:** Directly optimizes the competition metric over defect-containing images.
- **Auxiliary Presence Head (BCE with positive weights):** Predicts image-level defect existence. If the global probability is below our presence gate $\gamma$, we suppress all pixel predictions for that class, eliminating false positive penalties."

### Q4: What is the difference between RLE and a binary mask?
**Answer:**  
"Run-Length Encoding (RLE) is a lossless compression scheme that represents binary masks as alternating pairs of `[start_position, run_length]`. In Kaggle competitions, pixels are indexed 1-based and flattened in **column-major (Fortran) order**. For an image of size $128 \times 800$, there are $102,400$ total pixels. A mask with 50 defect pixels requires only a few integer pairs instead of storing 100,000 zeros."

### Q5: What is Exponential Moving Average (EMA) and why use it during fine-tuning?
**Answer:**  
"During our v3 fine-tuning stage, we maintain a shadow copy of the model weights updated after each batch:
$$\theta_{\text{EMA}} \leftarrow 0.995 \cdot \theta_{\text{EMA}} + 0.005 \cdot \theta_{\text{model}}$$
EMA acts as an ensemble over time. It dampens gradient variance caused by noisy background textures and rare defect oversampling, leading to smoother decision boundaries and improved test generalization."

### Q6: Why did you use 4-Flip Test-Time Augmentation (TTA)?
**Answer:**  
"Industrial metal strips possess reflectional symmetry across both horizontal and vertical axes. Flaws like scratches and patches remain valid physical defects under flips. By passing the image, its horizontal flip, vertical flip, and dual flip through the model and averaging the de-flipped sigmoid outputs, we smooth boundary noise and reduce prediction variance."

### Q7: Explain component-area filtering. What does it do?
**Answer:**  
"Component-area filtering uses 8-connectivity connected component analysis (`cv2.connectedComponentsWithStats`) to find the pixel area of every isolated defect blob. If a predicted defect component has fewer pixels than our calibrated threshold (e.g. 128 pixels for Defect A, 256 for Defect B/C), we zero it out. Our ablation study proved this eliminates over 85% of false positive specks, boosting leaderboard Dice significantly."

---

## Part 2: Mandatory Live Coding Snippets (Memorize & Understand These)

During L1 viva, examiners will ask you to write a small function on the spot. Here are the 4 most common prompts:

### Snippet 1: Implement Soft Dice Loss in PyTorch
```python
import torch
import torch.nn as nn

class SoftDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # logits: (B, C, H, W), targets: (B, C, H, W) binary
        probs = torch.sigmoid(logits)
        
        # Flatten spatial dimensions (H, W)
        probs = probs.view(probs.size(0), probs.size(1), -1)
        targets = targets.view(targets.size(0), targets.size(1), -1)
        
        intersection = (probs * targets).sum(dim=-1)
        cardinality = probs.sum(dim=-1) + targets.sum(dim=-1)
        
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()
```

### Snippet 2: Implement RLE Decoder from Scratch
```python
import numpy as np

def rle_decode(rle_str, shape=(128, 800)):
    """Decodes RLE string into binary mask of shape (H, W)."""
    h, w = shape
    mask = np.zeros(h * w, dtype=np.uint8)
    if not rle_str or rle_str.strip() == '':
        return mask.reshape(w, h).T
    
    pairs = np.asarray(rle_str.split(), dtype=np.int64).reshape(-1, 2)
    for start, length in pairs:
        mask[start - 1 : start - 1 + length] = 1
        
    # Transpose because Kaggle RLE is column-major (Fortran order)
    return mask.reshape(w, h).T
```

### Snippet 3: Implement RLE Encoder from Scratch
```python
import numpy as np

def rle_encode(mask):
    """Encodes binary mask (H, W) into column-major RLE string."""
    # Transpose and flatten to column-major order
    flat = np.pad(mask.T.reshape(-1), (1, 1))
    runs = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs[1::2] -= runs[::2]  # Calculate run lengths
    return ' '.join(map(str, runs))
```

### Snippet 4: Implement DoubleConv Block in PyTorch
```python
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.net(x)
```

---

## Part 3: L1 Viva Checklist

| Item | Requirement | Verification in Repo |
|:---|:---|:---|
| **1. Model Completion** | 3 unique models (Scratch, Pretrained, 3rd choice) | `src/models.py`, `notebooks/SurfaceGuard_Kaggle_Pipeline.ipynb` |
| **2. WandB Tracking** | Valid W&B runs comparing all 3 models | Project `[RollNo]-t32026`, comparison table logged |
| **3. GitHub Authenticity** | Modular repo, clear README, requirements.txt | Clean `/src`, `/notebooks`, `/deployment` structure |
| **4. Live Coding Check** | Write small function live | Practice the 4 snippets above |
| **5. Code Walkthrough** | Explain end-to-end pipeline | See architecture diagram in `README.md` & `REPORT.md` |
| **6. Report Understanding** | Explain numbers & failure modes | Review Section 5 & 6 of `REPORT.md` |
| **7. Kaggle Leaderboard** | Score $\ge 0.65$ using trained model | Achieved **0.65997** |
