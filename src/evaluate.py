import numpy as np
import cv2
import torch

COMMON_METRICS = [
    'foreground_dice',
    'macro_f1',
    'macro_iou',
    'pixel_accuracy',
    'presence_macro_f1',
    'presence_accuracy'
]

def filter_components(mask, min_pixels=32):
    """
    Suppresses connected defect components with pixel area below min_pixels.
    Crucial post-processing step to eliminate isolated speckle false positives.
    """
    n, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_pixels
    keep[0] = False  # Always exclude background component 0
    return keep[components]

def metrics_from_counts(tp, fp, fn, tn, presence_tp, presence_fp, presence_fn, presence_tn, dice_sum, positive_count):
    """
    Standard metrics aggregation across classes with 0.5 pixel threshold.
    """
    eps = 1e-7
    f1 = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + fp + fn + tn + eps)
    presence_f1 = 2 * presence_tp / (2 * presence_tp + presence_fp + presence_fn + eps)
    presence_accuracy = (presence_tp + presence_tn) / (presence_tp + presence_fp + presence_fn + presence_tn + eps)
    fg = dice_sum / np.maximum(positive_count, 1)

    return dict(
        foreground_dice=float(fg.mean()),
        macro_f1=float(f1.mean()),
        macro_iou=float(iou.mean()),
        pixel_accuracy=float(accuracy.mean()),
        presence_macro_f1=float(presence_f1.mean()),
        presence_accuracy=float(presence_accuracy.mean()),
        per_class_foreground_dice=fg.tolist(),
        per_class_f1=f1.tolist(),
        per_class_iou=iou.tolist()
    )

@torch.inference_mode()
def compute_validation_metrics(model, val_loader, threshold=0.5, num_classes=4, height=128, width=800):
    """
    Computes all common course evaluation metrics on validation dataset.
    """
    model.eval()
    C = num_classes
    tp = np.zeros(C); fp = np.zeros(C); fn = np.zeros(C); tn = np.zeros(C)
    pt = np.zeros(C); pf = np.zeros(C); pn = np.zeros(C); pnt = np.zeros(C)
    dice_sum = np.zeros(C); positive_count = np.zeros(C)

    for x, y in val_loader:
        with torch.autocast('cuda'):
            logits, _ = model(x.cuda(non_blocking=True))
        pred = logits.float().sigmoid().cpu() > threshold
        truth = y.bool()

        inter = (pred & truth).sum((2, 3))
        ps = pred.sum((2, 3))
        gs = truth.sum((2, 3))

        bt = inter.sum(0).numpy()
        bf = (pred & ~truth).sum((0, 2, 3)).numpy()
        bn = (~pred & truth).sum((0, 2, 3)).numpy()

        tp += bt
        fp += bf
        fn += bn
        tn += len(x) * height * width - bt - bf - bn

        present = gs > 0
        pred_present = ps > 0
        pt += (present & pred_present).sum(0).numpy()
        pf += (~present & pred_present).sum(0).numpy()
        pn += (present & ~pred_present).sum(0).numpy()
        pnt += (~present & ~pred_present).sum(0).numpy()

        dice = (2 * inter + 1e-7) / (ps + gs + 1e-7)
        dice_sum += (dice * present).sum(0).numpy()
        positive_count += present.sum(0).numpy()

    return metrics_from_counts(tp, fp, fn, tn, pt, pf, pn, pnt, dice_sum, positive_count)
