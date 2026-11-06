import os
import yaml
import torch
import wandb
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from dataset import SurfaceAnomalyDataset, get_transforms
from models.custom_unet import CustomUNet
from losses import BCEDiceLoss
from metrics import calculate_metrics
import segmentation_models_pytorch as smp
import segmentation_models_pytorch.losses as smp_losses

def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss = 0
    
    pbar = tqdm(loader, desc="Training")
    for images, masks in pbar:
        images, masks = images.to(device), masks.to(device)
        
        optimizer.zero_grad()
        
        
        with torch.amp.autocast('cuda' , enabled=scaler is not None):
            logits = model(images)
            loss = criterion(logits, masks)
            
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
            
        total_loss += loss.item()
        pbar.set_postfix({"loss": loss.item()})
        
    return total_loss / len(loader)

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    total_score = 0
    total_dice = 0
    
    pbar = tqdm(loader, desc="Validating")
    for images, masks in pbar:
        images, masks = images.to(device), masks.to(device)
        
        logits = model(images)
        loss = criterion(logits, masks)
        score, dice = calculate_metrics(logits, masks)
        
        total_loss += loss.item()
        total_score += score
        total_dice += dice
        
    return total_loss / len(loader), total_score / len(loader), total_dice / len(loader)

def main():
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    os.makedirs(config['training']['save_dir'], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    
    wandb.init(project=config['project_name'], name=config['run_name'], config=config)

    
    df = pd.read_csv(config['data']['train_csv'])
    
    
    unique_ids = df['image_id'].unique()
    train_ids, val_ids = train_test_split(unique_ids, test_size=0.15, random_state=42)
    
    train_df = df[df['image_id'].isin(train_ids)]
    val_df = df[df['image_id'].isin(val_ids)]
    
    train_tf, val_tf = get_transforms(config['training']['image_size'])
    
    train_dataset = SurfaceAnomalyDataset(train_df, config['data']['image_dir'], transforms=train_tf)
    val_dataset = SurfaceAnomalyDataset(val_df, config['data']['image_dir'], transforms=val_tf)
    
    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], 
                              shuffle=True, num_workers=config['training']['num_workers'],pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], 
                            shuffle=False, num_workers=config['training']['num_workers'],pin_memory=True)

    
    model = smp.UnetPlusPlus(
        encoder_name="se_resnext50_32x4d",
        encoder_weights="imagenet",
        in_channels=3,
        classes=4
    ).to(device)
    for param in model.encoder.parameters():
        param.requires_grad = False
        
    dice_loss = smp_losses.DiceLoss(mode='multilabel')
    focal_loss = smp_losses.FocalLoss(mode='multilabel')
    
    def combined_criterion(logits,targets):
        return dice_loss(logits,targets) + focal_loss(logits,targets)    
    criterion = combined_criterion
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min',      
        factor=0.5,      
        patience=2,      
        
    )
    scaler = torch.amp.GradScaler() if config['training']['mixed_precision'] and device.type == 'cuda' else None

    best_score = 0.0
    
    for epoch in range(config['training']['epochs']):
        print(f"\nEpoch {epoch+1}/{config['training']['epochs']}")
        
        if epoch == 3:
            print("Unfreezing se_resnext50_32x4d encoder for fine-tuning...")
            for param in model.encoder.parameters():
                param.requires_grad = True
        
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device)
        val_loss, val_score, val_dice = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        
        
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_comp_score": val_score,
            "val_dice": val_dice
        })
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Score: {val_score:.4f}")
        
        
        if val_score > best_score:
            best_score = val_score
            save_path = os.path.join(config['training']['save_dir'], "best_model_resnet34.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Saved new best model with score: {best_score:.4f}")

    wandb.finish()

if __name__ == "__main__":
    main()