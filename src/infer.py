import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import SurfaceDataset, encode, decode, CLASSES, C
from .models import build_segmentation_model
from .evaluate import filter_components

# Recorded high-performing thresholds (achieved 0.65997 on leaderboard)
DEFAULT_THRESHOLDS = {
    'defect_a': dict(blend=0.5, pixel=0.30, area=128, gate=0.4),
    'defect_b': dict(blend=0.5, pixel=0.40, area=256, gate=0.0),
    'defect_c': dict(blend=0.5, pixel=0.40, area=256, gate=0.4),
    'defect_d': dict(blend=1.0, pixel=0.40, area=512, gate=0.4),
}

@torch.inference_mode()
def predict_tta(model, x):
    """
    Four-flip Test-Time Augmentation (TTA):
    - Original
    - Horizontal Flip (-1)
    - Vertical Flip (-2)
    - Both Flips (-2, -1)
    """
    ps = []
    qs = []
    for flip in [(), (-1,), (-2,), (-2, -1)]:
        xx = x.flip(flip) if flip else x
        with torch.autocast('cuda'):
            logits, cls_logits = model(xx)
        p = logits.float().sigmoid()
        if flip:
            p = p.flip(flip)
        ps.append(p)
        qs.append(cls_logits.float().sigmoid())
    return torch.stack(ps).mean(0), torch.stack(qs).mean(0)

def generate_submission(model1_path, model2_path, spec1, spec2, sample_submission_csv, test_paths, out_csv_path, thresholds=None, batch_size=8):
    """
    Runs full ensemble inference with 4-flip TTA, class-specific calibrated thresholds,
    presence gating, component area noise filtering, and exports validated submission.csv.
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    sample_sub = pd.read_csv(sample_submission_csv, keep_default_na=False)
    test_ids = sample_sub.image_id.unique()

    # Load Model 1 (U-Net++ / EfficientNet-B3)
    m1 = build_segmentation_model(spec1['arch'], spec1['encoder'], pretrained=False).cuda()
    ck1 = torch.load(model1_path, map_location='cpu', weights_only=False)
    m1.load_state_dict(ck1['state'])
    m1.eval()

    # Load Model 2 (DeepLabV3+ / ResNet34)
    m2 = build_segmentation_model(spec2['arch'], spec2['encoder'], pretrained=False).cuda()
    ck2 = torch.load(model2_path, map_location='cpu', weights_only=False)
    m2.load_state_dict(ck2['state'])
    m2.eval()

    test_ds = SurfaceDataset(test_ids, test_paths, test=True)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    result = {}
    print(f"Generating predictions for {len(test_ids)} test images...")
    for batch_idx, (x, names) in enumerate(test_dl):
        x = x.cuda(non_blocking=True)
        p1, q1 = predict_tta(m1, x)
        p2, q2 = predict_tta(m2, x)

        p1 = p1.cpu().numpy()
        p2 = p2.cpu().numpy()
        q1 = q1.cpu().numpy()
        q2 = q2.cpu().numpy()

        for k, ident in enumerate(names):
            for c, cls_name in enumerate(CLASSES):
                cfg = thresholds[cls_name]
                b = cfg['blend']
                p = b * p1[k, c] + (1.0 - b) * p2[k, c]
                q = b * q1[k, c] + (1.0 - b) * q2[k, c]

                mask = p > cfg['pixel']

                # Minimum area filtering and presence gate
                if mask.sum() <= cfg['area'] or q < cfg['gate']:
                    mask[:] = False
                elif cfg.get('component_filter', False):
                    mask = filter_components(mask, min_pixels=cfg.get('min_component_area', 32))

                result[(ident, cls_name)] = encode(mask)

        if (batch_idx + 1) % 25 == 0:
            print(f"Processed {min((batch_idx + 1) * batch_size, len(test_ids))}/{len(test_ids)} images...")

    submission = sample_sub.copy()
    submission['mask_rle'] = [result[(r.image_id, r.defect_type)] for r in submission.itertuples()]

    # Format assertions
    assert len(submission) == len(sample_sub), "Submission row count mismatch!"
    assert submission[['ID', 'image_id', 'defect_type']].equals(sample_sub[['ID', 'image_id', 'defect_type']])

    # Replace empty string with single space sentinel (Kaggle standard to prevent null NaN interpretation)
    submission['mask_rle'] = submission['mask_rle'].replace('', ' ')
    submission.to_csv(out_csv_path, index=False)

    # Verification readback
    readback = pd.read_csv(out_csv_path, keep_default_na=False)
    assert readback.equals(submission), "Readback mismatch!"
    assert not readback.isna().any().any(), "Submission contains NaN values!"
    print(f"Successfully generated and verified submission: {out_csv_path}")
    print(f"Total rows: {len(readback)}, Unique images: {readback.image_id.nunique()}")
    return out_csv_path
