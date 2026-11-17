import os
import sys
import copy
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import SurfaceDataset, create_stratified_split, CLASSES, C
from .models import ScratchUNet, build_segmentation_model
from .loss import MultiTaskDefectLoss
from .evaluate import compute_validation_metrics, COMMON_METRICS

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def init_wandb(project, entity, name, config, mode='online'):
    try:
        import wandb
        run = wandb.init(
            project=project,
            entity=entity,
            name=name,
            config=config,
            mode=mode,
            reinit=True
        )
        return run
    except Exception as e:
        print(f"[Warning] WandB initialization skipped or failed: {e}")
        return None

def train_epoch(model, dataloader, optimizer, scaler, criterion):
    model.train()
    total_loss = 0.0
    for x, y in dataloader:
        x = x.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast('cuda'):
            logits, cls_logits = model(x)
            loss = criterion(logits, cls_logits, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.detach().item()

    return total_loss / len(dataloader)

def train_scratch_model(tr_ids, va_ids, paths, labels, out_dir, epochs=8, batch_size=8, wandb_project=None, wandb_mode='online'):
    set_seed(42)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / 'scratch_unet.pt'

    train_ds = SurfaceDataset(tr_ids, paths, labels, augment=True)
    val_ds = SurfaceDataset(va_ids, paths, labels, augment=False)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    class_pos = torch.tensor(labels.loc[tr_ids].ne('').sum().to_numpy(), device='cuda', dtype=torch.float32)
    cls_weight = ((len(tr_ids) - class_pos) / class_pos.clamp_min(1)).clamp(1, 8)
    criterion = MultiTaskDefectLoss(cls_weight=cls_weight)

    model = ScratchUNet(in_channels=3, classes=C).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda')

    run = init_wandb(
        project=wandb_project,
        entity=None,
        name='scratch_unet-baseline',
        config=dict(model='scratch_unet', epochs=epochs, lr=1e-3, batch_size=batch_size),
        mode=wandb_mode
    )

    best_dice = -1.0
    print("=== Training Scratch U-Net (8 Epochs) ===")
    for ep in range(epochs):
        train_loss = train_epoch(model, train_dl, optimizer, scaler, criterion)
        scheduler.step()
        metrics = compute_validation_metrics(model, val_dl)
        score = metrics['foreground_dice']

        print(f"Scratch U-Net Epoch {ep+1}/{epochs} | Loss: {train_loss:.4f} | Val Dice: {score:.4f} | Macro F1: {metrics['macro_f1']:.4f}")
        if run:
            log_data = dict(epoch=ep+1, train_loss=train_loss, lr=optimizer.param_groups[0]['lr'])
            log_data.update({f'val/{k}': metrics[k] for k in COMMON_METRICS})
            run.log(log_data)

        if score > best_dice:
            best_dice = score
            torch.save(dict(
                state=model.state_dict(),
                epoch=ep+1,
                split_ids=tr_ids.tolist(),
                foreground_dice=score,
                metrics=metrics
            ), ckpt_path)

    if run:
        run.summary.update({f'best/{k}': metrics[k] for k in COMMON_METRICS})
        run.finish()

    return ckpt_path

def train_pretrained_model(spec, tr_ids, va_ids, paths, labels, out_dir, epochs=8, batch_size=8, wandb_project=None, wandb_mode='online'):
    set_seed(42)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{spec['tag']}.pt"

    train_ds = SurfaceDataset(tr_ids, paths, labels, augment=True)
    val_ds = SurfaceDataset(va_ids, paths, labels, augment=False)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    class_pos = torch.tensor(labels.loc[tr_ids].ne('').sum().to_numpy(), device='cuda', dtype=torch.float32)
    cls_weight = ((len(tr_ids) - class_pos) / class_pos.clamp_min(1)).clamp(1, 8)
    criterion = MultiTaskDefectLoss(cls_weight=cls_weight)

    model = build_segmentation_model(spec['arch'], spec['encoder'], pretrained=True).cuda()
    optimizer = torch.optim.AdamW([
        dict(params=model.encoder.parameters(), lr=1e-4),
        dict(params=model.decoder.parameters(), lr=5e-4),
        dict(params=model.segmentation_head.parameters(), lr=5e-4),
        dict(params=model.classification_head.parameters(), lr=5e-4)
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda')

    run = init_wandb(
        project=wandb_project,
        entity=None,
        name=f"{spec['tag']}-baseline",
        config=dict(model=spec['tag'], arch=spec['arch'], encoder=spec['encoder'], epochs=epochs, batch_size=batch_size),
        mode=wandb_mode
    )

    best_dice = -1.0
    print(f"=== Training {spec['tag']} ({spec['arch']}/{spec['encoder']}) ===")
    for ep in range(epochs):
        train_loss = train_epoch(model, train_dl, optimizer, scaler, criterion)
        scheduler.step()
        metrics = compute_validation_metrics(model, val_dl)
        score = metrics['foreground_dice']

        print(f"{spec['tag']} Epoch {ep+1}/{epochs} | Loss: {train_loss:.4f} | Val Dice: {score:.4f} | Macro F1: {metrics['macro_f1']:.4f}")
        if run:
            log_data = dict(epoch=ep+1, train_loss=train_loss, lr=optimizer.param_groups[0]['lr'])
            log_data.update({f'val/{k}': metrics[k] for k in COMMON_METRICS})
            run.log(log_data)

        if score > best_dice:
            best_dice = score
            torch.save(dict(
                state=model.state_dict(),
                spec=spec,
                epoch=ep+1,
                split_ids=tr_ids.tolist(),
                foreground_dice=score,
                metrics=metrics
            ), ckpt_path)

    if run:
        run.summary.update({f'best/{k}': metrics[k] for k in COMMON_METRICS})
        run.finish()

    return ckpt_path

def finetune_v3_ema(spec, base_ckpt, tr_ids, va_ids, paths, labels, out_dir, fine_tune_epochs=3, schedule_epochs=16, wandb_project=None, wandb_mode='online'):
    set_seed(42)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / 'unetpp_b3.pt'

    # Weighted sampler to oversample images containing rare defect types
    present = labels.loc[tr_ids].apply(lambda col: col.astype(str).str.strip().ne('')).to_numpy().astype(float)
    frequency = present.mean(0).clip(0.02)
    weights = (1 + (present / (frequency * 4)).sum(1)).clip(1, 8)
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(tr_ids), replacement=True)

    train_ds = SurfaceDataset(tr_ids, paths, labels, augment=True)
    val_ds = SurfaceDataset(va_ids, paths, labels, augment=False)
    fine_dl = DataLoader(train_ds, batch_size=8, sampler=sampler, num_workers=2, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

    class_pos = torch.tensor(labels.loc[tr_ids].ne('').sum().to_numpy(), device='cuda', dtype=torch.float32)
    cls_weight = ((len(tr_ids) - class_pos) / class_pos.clamp_min(1)).clamp(1, 8)
    criterion = MultiTaskDefectLoss(cls_weight=cls_weight)

    model = build_segmentation_model(spec['arch'], spec['encoder'], pretrained=False).cuda()
    ck = torch.load(base_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['state'])
    best_dice = float(ck['foreground_dice'])

    # Exponential Moving Average shadow model
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW([
        dict(params=model.encoder.parameters(), lr=3e-5),
        dict(params=model.decoder.parameters(), lr=1e-4),
        dict(params=model.segmentation_head.parameters(), lr=1e-4),
        dict(params=model.classification_head.parameters(), lr=1e-4)
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, schedule_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda')

    run = init_wandb(
        project=wandb_project,
        entity=None,
        name='unetpp_b3_finetuned',
        config=dict(model='unetpp_b3', phase='fine_tuning', epochs=fine_tune_epochs, sampler='rare_defect_weighted', ema_decay=0.995),
        mode=wandb_mode
    )

    print("=== Fine-Tuning U-Net++ with EMA and Rare Defect Sampling (3 Epochs) ===")
    for ep in range(fine_tune_epochs):
        model.train()
        total_loss = 0.0
        for x, y in fine_dl:
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast('cuda'):
                logits, cls_logits = model(x)
                loss = criterion(logits, cls_logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.detach().item()

            # Update EMA weights (0.995 / 0.005)
            with torch.no_grad():
                for ep_param, m_param in zip(ema.parameters(), model.parameters()):
                    ep_param.mul_(0.995).add_(m_param, alpha=0.005)
                for ep_buf, m_buf in zip(ema.buffers(), model.buffers()):
                    ep_buf.copy_(m_buf)

        scheduler.step()
        metrics = compute_validation_metrics(ema, val_dl)
        score = metrics['foreground_dice']

        print(f"EMA Fine-Tuning Epoch {ep+1}/{fine_tune_epochs} | Loss: {total_loss/len(fine_dl):.4f} | EMA Dice: {score:.4f}")
        if run:
            log_data = dict(epoch=ep+1, train_loss=total_loss/len(fine_dl), lr=optimizer.param_groups[0]['lr'])
            log_data.update({f'val/{k}': metrics[k] for k in COMMON_METRICS})
            run.log(log_data)

        if score > best_dice:
            best_dice = score
            torch.save(dict(
                state=ema.state_dict(),
                spec=spec,
                epoch=8 + ep + 1,
                split_ids=tr_ids.tolist(),
                foreground_dice=score,
                metrics=metrics
            ), destination)

    if run:
        run.summary.update({f'best/{k}': metrics[k] for k in COMMON_METRICS})
        run.finish()

    return destination
