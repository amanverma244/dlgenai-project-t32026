import os
import hashlib
import random
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

H, W = 128, 800
C = 4
CLASSES = ['defect_a', 'defect_b', 'defect_c', 'defect_d']
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]

def decode(rle_str, h=H, w=W):
    """
    Decodes Run-Length-Encoded (RLE) string into a binary mask of shape (H, W).
    Pairs of (start_position, length), 1-indexed, column-major order.
    """
    out = np.zeros(h * w, np.uint8)
    if str(rle_str).strip():
        r = np.asarray(str(rle_str).split(), dtype=np.int64).reshape(-1, 2)
        assert (r[:, 0] >= 1).all() and (r[:, 1] > 0).all() and (r.sum(1) <= h * w + 1).all()
        for a, n in r:
            out[a - 1 : a - 1 + n] = 1
    return out.reshape(w, h).T

def encode(mask):
    """
    Encodes binary mask (H, W) into column-major Run-Length-Encoded (RLE) string.
    """
    flat = np.pad(np.asarray(mask, np.uint8).T.reshape(-1), (1, 1))
    r = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    r[1::2] -= r[::2]
    return ' '.join(map(str, r))

class SurfaceDataset(Dataset):
    """
    PyTorch Dataset for industrial strip defect images.
    Returns normalized tensor of shape (3, H, W) and mask tensor (4, H, W).
    """
    def __init__(self, ids, paths, labels=None, augment=False, test=False, input_channels=3):
        self.ids = list(ids)
        self.paths = paths
        self.labels = labels
        self.augment = augment
        self.test = test
        self.input_channels = input_channels
        self.mean = MEAN if input_channels == 3 else np.array([0.5], np.float32)[:, None, None]
        self.std = STD if input_channels == 3 else np.array([0.25], np.float32)[:, None, None]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        ident = self.ids[k]
        path = self.paths[ident]
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Failed to read image at: {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        if self.input_channels == 1:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[..., None]

        if not self.test:
            # Decode RLE for all 4 defect classes
            mask = np.stack([decode(self.labels.loc[ident, col]) for col in CLASSES], axis=-1)

        if self.augment:
            if random.random() < 0.5:
                image = image[:, ::-1]
                mask = mask[:, ::-1]
            if random.random() < 0.5:
                image = image[::-1]
                mask = mask[::-1]
            if random.random() < 0.6:
                # Random brightness & contrast
                gain = random.uniform(0.85, 1.15)
                bias = random.uniform(-0.04, 0.04)
                image = np.clip(image * gain + bias, 0.0, 1.0)

        x = torch.from_numpy(((image.transpose(2, 0, 1) - self.mean) / self.std).copy())

        if self.test:
            return x, ident

        y = torch.from_numpy(mask.transpose(2, 0, 1).copy()).float()
        return x, y

def get_hash_groups(ids, paths):
    """
    Groups images by SHA-256 hash to prevent identical images from leaking across train/val splits.
    """
    groups = {}
    for i in ids:
        h = hashlib.sha256(paths[i].read_bytes()).hexdigest()
        groups.setdefault(h, []).append(i)
    return groups

def create_stratified_split(labels, paths, seed=42, test_size=0.15, strategy='multilabel_group'):
    """
    Splits image IDs into train and validation sets using exact-image group stratification.
    """
    ids = labels.index.to_numpy()
    groups = get_hash_groups(ids, paths)
    group_keys = np.array(list(groups))

    # Bitmask of defect presence per group
    strata = np.array([
        int(np.any(labels.loc[groups[h]].ne('').to_numpy(), axis=0).dot(2 ** np.arange(C)))
        for h in group_keys
    ])

    if strategy == 'multilabel_group':
        try:
            from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
            multilabel = ((np.asarray(strata, dtype=np.int64)[:, None] >> np.arange(C)) & 1).astype(int)
            splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            left, right = next(splitter.split(np.zeros((len(group_keys), 1)), multilabel))
            tr_groups, va_groups = group_keys[left], group_keys[right]
        except ImportError:
            tr_groups, va_groups = train_test_split(group_keys, test_size=test_size, random_state=seed)
    else:
        tr_groups, va_groups = train_test_split(group_keys, test_size=test_size, random_state=seed)

    tr_ids = np.array([i for h in tr_groups for i in groups[h]])
    va_ids = np.array([i for h in va_groups for i in groups[h]])

    # Split validation into calibration and audit sets
    va_strata = np.array([
        int(np.any(labels.loc[groups[h]].ne('').to_numpy(), axis=0).dot(2 ** np.arange(C)))
        for h in va_groups
    ])
    cal_groups, audit_groups = train_test_split(va_groups, test_size=0.5, random_state=seed)
    cal_idx = np.flatnonzero(np.isin(va_ids, [i for h in cal_groups for i in groups[h]]))
    audit_idx = np.flatnonzero(np.isin(va_ids, [i for h in audit_groups for i in groups[h]]))

    return tr_ids, va_ids, cal_idx, audit_idx
