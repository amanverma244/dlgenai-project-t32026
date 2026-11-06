import os
import cv2
import yaml
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import albumentations as A
import segmentation_models_pytorch as smp
from albumentations.pytorch import ToTensorV2

from models.custom_unet import CustomUNet

def rle_encode(mask):
    """Converts a binary mask array back into Kaggle's RLE string format."""
    pixels = mask.flatten(order='F')
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)

def get_test_transforms(image_size):
    return A.Compose([
        A.Resize(image_size[0], image_size[1]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
def remove_small_defects(mask, min_size=500):
    
    mask = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) < min_size:
            cv2.drawContours(mask, [contour], -1, 0, -1) 
    return mask    

def main():
    
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = smp.UnetPlusPlus(
        encoder_name="se_resnext50_32x4d",
        encoder_weights=None, 
        in_channels=3,
        classes=4
    ).to(device)
    
    
    model_path = os.path.join(config['training']['save_dir'], "best_model_resnet34.pth")
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    test_img_dir = "/kaggle/input/notebooks/amandeveloper001/dl-23f3001124-notebook-t32026/dlgenai-project-t32026/data/test" 
    for root, dirs, files in os.walk("/kaggle/input"):
        if "test" in root.lower() and any(f.endswith(".jpg") for f in files):
            test_img_dir = root
            print(f"\nSUCCESS: Auto-detected Kaggle test folder at: {test_img_dir}")
            break

    sub_df = pd.read_csv("./data/sample_submission.csv")
    transforms = get_test_transforms(config['training']['image_size'])
    predictions = []
    
    print("Running fast inference with TTA...")
    unique_images = sub_df['image_id'].unique()
    
    
    min_sizes = [500, 600, 1000, 800]    
    class_thresholds = [0.55, 0.55, 0.50, 0.50]  

    with torch.no_grad():
        for img_name in tqdm(unique_images):
            
            if "." not in img_name:
                img_path = os.path.join(test_img_dir, f"{img_name}.jpg")
                if not os.path.exists(img_path):
                    img_path = os.path.join(test_img_dir, f"{img_name}.png")
            else:
                img_path = os.path.join(test_img_dir, img_name)
            
            if not os.path.exists(img_path):
                print(f"\nCRITICAL ERROR: Could not find image at {img_path}")
                image = np.zeros((256, 512, 3), dtype=np.uint8)
            else:
                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
            orig_h, orig_w = image.shape[:2]
            tensor_img = transforms(image=image)['image'].unsqueeze(0).to(device)
            
            with torch.amp.autocast('cuda'):
                
                logits_normal = model(tensor_img)
                probs_normal = torch.sigmoid(logits_normal)
                
                tensor_img_flipped = torch.flip(tensor_img, dims=[3]) 
                logits_flipped = model(tensor_img_flipped)
                probs_flipped = torch.sigmoid(logits_flipped)
                probs_flipped_back = torch.flip(probs_flipped, dims=[3]) 
                
                probs = (probs_normal + probs_flipped_back) / 2.0
                
            
            probs = probs.squeeze(0).cpu().numpy()
            defect_mapping = {0: "defect_a", 1: "defect_b", 2: "defect_c", 3: "defect_d"}
            
            for class_idx in range(4):
                
                mask = probs[class_idx] > class_thresholds[class_idx]
                mask = cv2.resize(mask.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                
                
                if mask.sum() < min_sizes[class_idx]: 
                    rle = ""
                else:
                    mask = remove_small_defects(mask, min_size=400)
                    rle = rle_encode(mask)
                    
                predictions.append({
                  'image_id': img_name.replace('.jpg', ''),
                  'defect_type': defect_mapping[class_idx],
                  'mask_rle': rle
                })

    final_sub = pd.DataFrame(predictions)
    final_sub.to_csv("submission.csv", index=False)
    print("Saved submission.csv!")

if __name__ == "__main__":
    main()