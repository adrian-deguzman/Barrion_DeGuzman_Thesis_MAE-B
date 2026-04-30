import torch
import torch.nn as nn
from tqdm import tqdm

def train_linear_probe(lp_model, train_loader, config):
    """
    Executes Linear Probing. The backbone MUST be frozen prior to being passed here.
    Uses standard SGD with Momentum as is standard in contrastive linear evaluation.
    """
    device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    lp_model.to(device)
    
    epochs = config.get('lp_epochs', 100)
    
    # Only pass the fully connected layer parameters to the optimizer
    optimizer = torch.optim.SGD(
        lp_model.fc.parameters(),
        lr=config.get('lp_lr', 0.1),
        momentum=config.get('lp_momentum', 0.9),
        weight_decay=config.get('lp_weight_decay', 0.0)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    print("\n--- Starting Linear Probing Training ---")
    for epoch in range(epochs):
        lp_model.train()
        # Force backbone into eval mode to freeze BatchNorm statistics
        lp_model.backbone.eval() 
        
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"LP Epoch {epoch+1}/{epochs}", leave=False)
        
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = lp_model(inputs)
            loss = criterion(outputs, targets)
            
            loss.backward()
            optimizer.step()

            loss_val = loss.item()
            total_loss += loss_val
            pbar.set_postfix({'loss': f"{loss_val:.4f}"})

        scheduler.step()

        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            avg_loss = total_loss / len(train_loader)
            print(f"[Linear Probing] Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")

    return lp_model