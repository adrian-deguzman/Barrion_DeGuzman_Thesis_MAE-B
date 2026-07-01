import torch
import torch.nn as nn
import torch.nn.functional as F

def byol_loss_fn(x, y):
    """
    Computes the cosine similarity loss between the online prediction 
    and the target projection for semantic invariance.
    """
    x = F.normalize(x, dim=1)
    y = F.normalize(y, dim=1)
    return 2 - 2 * (x * y).sum(dim=-1)

class HybridMAELoss(nn.Module):
    """
    The composite objective function for MAE-B.
    Balances localized pixel inpainting (MSE) with global semantic consistency (BYOL).
    """
    def __init__(self, loss_weight=0.4):
        super().__init__()
        self.mae_criterion = nn.MSELoss()
        self.w = loss_weight

    def forward(self, recon_img, original_view, online_pred, target_proj):
        # Generative spatial reconstruction penalty
        loss_mae = self.mae_criterion(recon_img, original_view)
        
        # Contrastive semantic invariance penalty
        loss_byol = byol_loss_fn(online_pred, target_proj).mean()
        
        # Total Hybrid Loss calculation
        total_loss = (self.w * loss_mae) + ((1 - self.w) * loss_byol)
        
        return total_loss, loss_mae, loss_byol