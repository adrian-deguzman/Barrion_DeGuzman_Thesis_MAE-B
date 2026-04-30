import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

def train_segmentation(model, train_loader, config):
    device = config['device']
    model.to(device)
    
    # Handle severe class imbalance in tumor sub-regions
    loss_weights = torch.tensor(config['loss_weights']).float().to(device)
    loss_fn = nn.CrossEntropyLoss(weight=loss_weights)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'], eta_min=config['min_lr'])

    loss_history = []
    best_loss = float('inf')

    print("\n--- Starting MAE-BYOL Segmentation Fine-Tuning ---")
    for e in range(config['epochs']):
        model.train()
        batch_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {e+1}/{config['epochs']}")
        
        for img, mask in pbar:
            img, mask = img.to(device), mask.to(device)
            
            optimizer.zero_grad()
            pred = model(img)
            loss = loss_fn(pred, mask)
            
            loss.backward()
            optimizer.step()
            
            batch_losses.append(loss.item())
            pbar.set_postfix(loss=loss.item())

        avg_epoch_loss = np.mean(batch_losses)
        loss_history.append(avg_epoch_loss)

        print(f"[Epoch {e+1:02d}] Loss: {avg_epoch_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.1e}")
        scheduler.step()

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            torch.save(model.state_dict(), config['seg_model_path'])
            print(f"⭐--> Best segmentation model saved with Loss: {best_loss:.4f}")

    print(f"Fine-tuning completed. Best model weights are saved at: {config['seg_model_path']}")
    return config['seg_model_path'], loss_history