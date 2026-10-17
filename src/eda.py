import os
import cv2
import pandas as pd
from utils import rle_decode


DATA_DIR = './data'
TRAIN_CSV = os.path.join(DATA_DIR, 'train.csv')
TRAIN_IMAGES_DIR = os.path.join(DATA_DIR, 'train')

def check_indexing(df: pd.DataFrame) -> int:
    min_start = float('inf')
    for rle in df['mask_rle'].dropna().head(100):
        starts = [int(x) for x in rle.split()[0::2]]
        min_start = min(min_start, min(starts))
    return min_start

def run_eda():
    if not os.path.exists(TRAIN_CSV):
        print(f"Error: {TRAIN_CSV} not found. Please check your data folder.")
        return
        
    df = pd.read_csv(TRAIN_CSV)
    print(f"Total rows in train.csv: {len(df)}")
    
    
    index_base = check_indexing(df)
    print(f"Minimum RLE start index detected: {index_base} (implies {index_base}-based indexing)")
    
    
    sample_imgs = df['image_id'].unique()[:5]
    shapes = set()
    for img_id in sample_imgs:
        img_path = os.path.join(TRAIN_IMAGES_DIR, img_id)
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            if img is not None:
                shapes.add(img.shape)
        else:
            print(f"Warning: Image not found at {img_path}")
            
    print(f"Sample image dimensions (H, W, C): {shapes}")
    
    
    df['is_empty'] = df['mask_rle'].isna() | (df['mask_rle'] == '')
    
    print("\nDefect Frequency per Category:")
    print(df[~df['is_empty']]['defect_type'].value_counts())
    
    total_images = df['image_id'].nunique()
    images_with_defects = df[~df['is_empty']]['image_id'].nunique()
    print(f"\nImages with at least 1 defect: {images_with_defects} / {total_images} ({(images_with_defects/total_images)*100:.2f}%)")
    
    total_rows = len(df)
    empty_rows = df['is_empty'].sum()
    print(f"Total Empty Masks (rows): {empty_rows} / {total_rows} ({(empty_rows/total_rows)*100:.2f}%)")

if __name__ == "__main__":
    run_eda()