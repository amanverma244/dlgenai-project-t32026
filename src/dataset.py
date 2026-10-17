import os
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from utils import rle_decode

class SurfaceAnomalyDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_dir: str, transforms=None):
        
        self.image_ids = df['image_id'].unique()
        self.df = df.set_index(['image_id', 'defect_type'])
        self.image_dir = image_dir
        self.transforms = transforms
        self.defect_types = ['defect_a', 'defect_b', 'defect_c', 'defect_d']

    def __len__(self):
        return len(self.image_ids)

    def _get_image_path(self, img_id):
        
        for ext in ['', '.jpg', '.png']:
            path = os.path.join(self.image_dir, img_id + ext)
            if os.path.exists(path):
                return path
        raise FileNotFoundError(f"Image {img_id} not found in {self.image_dir}")

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_path = self._get_image_path(img_id)
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        shape = image.shape[:2]

        masks = []
        for defect in self.defect_types:
            try:
                rle = self.df.loc[(img_id, defect), 'mask_rle']
                mask = rle_decode(rle, shape, index_offset=1)
            except KeyError:
                mask = np.zeros(shape, dtype=np.uint8)
            masks.append(mask)
        
        mask_stack = np.stack(masks, axis=-1)

        if self.transforms:
            augmented = self.transforms(image=image, mask=mask_stack)
            image = augmented['image']
            mask_stack = augmented['mask']
            mask_stack = mask_stack.permute(2, 0, 1).float()
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask_stack = torch.from_numpy(mask_stack.transpose(2, 0, 1)).float()

        return image, mask_stack

def get_transforms(image_size=(256, 512)):
    train_transform = A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    val_transform = A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    return train_transform, val_transform