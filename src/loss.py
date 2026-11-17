import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskDefectLoss(nn.Module):
    """
    Combined loss function for industrial surface defect segmentation:
    1. Pixel Focal Loss (down-weights well-classified background pixels)
    2. Soft Dice Loss (directly optimizes foreground overlap for present defects)
    3. Auxiliary Defect Presence Loss (BCE with positive weight to suppress false positives)
    """
    def __init__(self, cls_weight=None, mode='focal_dice_aux', aux_weight=0.2):
        super().__init__()
        self.mode = mode
        self.aux_weight = aux_weight
        self.cls_weight = cls_weight

    def forward(self, logits, cls_logits, targets):
        """
        logits: (B, C, H, W) raw pixel segmentation predictions
        cls_logits: (B, C) raw image-level defect presence predictions
        targets: (B, C, H, W) binary ground truth masks
        """
        prob = torch.sigmoid(logits)
        target_presence = (targets.sum(dim=(2, 3)) > 0).float()

        # 1. Focal / BCE Loss
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = prob * targets + (1.0 - prob) * (1.0 - targets)
        focal = ((1.0 - pt).square() * bce).mean()

        # 2. Soft Dice Loss on positive masks
        dice_num = 2.0 * (prob * targets).sum(dim=(2, 3)) + 1.0
        dice_den = prob.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + 1.0
        dice_score = dice_num / dice_den
        dice_loss = ((1.0 - dice_score) * target_presence).sum() / target_presence.sum().clamp_min(1.0)

        # 3. Auxiliary Classification BCE
        cl_loss = F.binary_cross_entropy_with_logits(
            cls_logits, target_presence, pos_weight=self.cls_weight
        )

        if self.mode == 'focal_dice_aux':
            return focal + dice_loss + self.aux_weight * cl_loss
        elif self.mode == 'bce_dice_aux':
            return bce.mean() + dice_loss + self.aux_weight * cl_loss
        else:
            raise ValueError(f"Unknown loss mode: {self.mode}")
