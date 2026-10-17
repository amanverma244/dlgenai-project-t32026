import torch
import numpy as np

def calculate_metrics(preds, targets, threshold=0.5):
    """
    Simulates the competition metric: 
    0.70 * ForegroundDice + 0.20 * FalsePositiveScore + 0.10 * EmptyAccuracy
    """
    
    preds = (torch.sigmoid(preds) > threshold).float()
    
    batch_size, num_classes, _, _ = preds.shape
    total_dice = 0.0
    total_fp_score = 0.0
    total_empty_acc = 0.0
    
    fg_count = 0
    bg_count = 0

    for b in range(batch_size):
        for c in range(num_classes):
            p = preds[b, c].flatten()
            t = targets[b, c].flatten()
            
            p_sum = p.sum().item()
            t_sum = t.sum().item()
            
            
            if t_sum > 0:
                intersection = (p * t).sum().item()
                dice = (2.0 * intersection) / (p_sum + t_sum + 1e-6)
                total_dice += dice
                fg_count += 1
            
            else:
                if p_sum == 0:
                    
                    total_empty_acc += 1.0
                    total_fp_score += 1.0
                else:
                    
                    penalty = max(0.0, 1.0 - (p_sum / (p.shape[0] * 0.1))) 
                    total_fp_score += penalty
                bg_count += 1
                
    avg_dice = total_dice / max(1, fg_count)
    avg_fp = total_fp_score / max(1, bg_count)
    avg_empty = total_empty_acc / max(1, bg_count)
    
    
    competition_score = (0.70 * avg_dice) + (0.20 * avg_fp) + (0.10 * avg_empty)
    
    return competition_score, avg_dice