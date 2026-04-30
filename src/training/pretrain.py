import torch
import math
import numpy as np
from tqdm import tqdm
from .losses import HybridMAELoss

def train_mae_byol(model, train_loader, config):
    device = config['device']
    model.to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['base_learning_rate'], weight_decay=config['weight_decay'])
    loss_fn = HybridMAELoss(loss_weight=config['loss_weight'])

    total_loss_history, mae_loss_history, byol_loss_history = [], [], []
    best_loss = float('inf')

    total_epochs = config['total_epoch']
    warmup_epochs = max(1, int(total_epochs * 0.1)) 
    min_lr = 1e-6
    max_lr = config['base_learning_rate']

    for e in range(total_epochs):
        # 1. Update learning rate (Linear Warmup + Cosine Decay)
        if e < warmup_epochs:
            current_lr = max_lr * ((e + 1) / warmup_epochs)
        else:
            progress = (e - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
            current_lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr

        model.train()
        batch_total_loss, batch_mae_loss, batch_byol_loss = [], [], []
        pbar = tqdm(train_loader, desc=f"Epoch {e+1}/{total_epochs}")
        
        for views in pbar:
            # Handle variable dataloader outputs (BraTS yields 4 items, CIFAR yields 2)
            view1 = views[0].to(device)
            view2 = views[1].to(device) if isinstance(views[1], torch.Tensor) else views[0][1].to(device) # CIFAR wrapper
            
            optimizer.zero_grad()
            recon_img, online_pred, target_proj = model(view1, view2)
            
            # Utilize the isolated HybridMAELoss function
            loss, loss_mae, loss_byol = loss_fn(recon_img, view1, online_pred, target_proj)
            
            loss.backward()
            optimizer.step()
            
            # Asynchronous Momentum Update for Target Network
            model._update_target_network()
            
            batch_total_loss.append(loss.item())
            batch_mae_loss.append(loss_mae.item())
            batch_byol_loss.append(loss_byol.item())

            pbar.set_postfix(loss=loss.item(), lr=f"{current_lr:.2e}")

        avg_epoch_loss = np.mean(batch_total_loss)
        total_loss_history.append(avg_epoch_loss)
        mae_loss_history.append(np.mean(batch_mae_loss))
        byol_loss_history.append(np.mean(batch_byol_loss))

        print(f'[Epoch {e+1:03d}] Total: {total_loss_history[-1]:.4f} | MAE: {mae_loss_history[-1]:.4f} | BYOL: {byol_loss_history[-1]:.4f}')

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            # Save strictly the encoder weights for easier downstream transfer, or the full dict if configured
            torch.save(model.state_dict(), config['model_path'])
            print(f"⭐--> Best model saved with Total Loss: {best_loss:.4f}")

    print(f"Pre-training completed. Best model weights are saved at: {config['model_path']}")
    return config['model_path'], total_loss_history, mae_loss_history, byol_loss_history