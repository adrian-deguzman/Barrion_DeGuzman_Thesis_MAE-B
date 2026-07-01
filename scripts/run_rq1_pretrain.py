import os
import yaml
import torch
import itertools
import argparse
from torch.utils.data import DataLoader

from src.data.datasets import BrainMRIDataset
from src.data.transforms import get_brats_transforms
from src.models.mae_b import MAE_BYOL
from src.training.pretrain import train_mae_byol
from src.evaluation.metrics import evaluate_reconstruction_metrics
from src.utils.logger import CSVLogger

def main(config_path):
    with open(config_path, 'r') as f:
        base_config = yaml.safe_load(f)
        
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    base_config['device'] = device
    os.makedirs('temp_models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    logger = CSVLogger(base_config['output_csv'])
    
    # Extract dynamic grid keys based on the config file
    grid_keys = [k for k, v in base_config.items() if isinstance(v, list) and k != 'loss_weights']
    grid_values = [base_config[k] for k in grid_keys]
    combinations = [dict(zip(grid_keys, v)) for v in itertools.product(*grid_values)]
    
    # Dummy data loading - replace 'dataset_root' with your actual path
    dataset_root = "data/raw/brats_2018"
    all_patients = [p for p in os.listdir(dataset_root) if not p.startswith(".")]
    train_patients, val_patients = all_patients[:int(0.8*len(all_patients))], all_patients[int(0.8*len(all_patients)):]
    
    train_ds = BrainMRIDataset(dataset_root, patients=train_patients, transform=get_brats_transforms())
    val_ds = BrainMRIDataset(dataset_root, patients=val_patients, transform=None)
    
    print(f"Starting RQ1 Pre-training with {len(combinations)} configurations.")
    
    for idx, combo in enumerate(combinations):
        print(f"\n=== Configuration {idx+1}/{len(combinations)}: {combo} ===")
        
        # Merge combo into config
        run_config = base_config.copy()
        run_config.update(combo)
        run_config['model_path'] = f"temp_models/rq1_run_{idx}.pt"
        
        train_loader = DataLoader(train_ds, batch_size=run_config['batch_size'], shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=run_config['batch_size'], shuffle=False, num_workers=4)
        
        model = MAE_BYOL(run_config).to(device)
        
        # Pre-train
        train_mae_byol(model, train_loader, run_config)
        
        # Evaluate 
        mse_val, psnr_val, ssim_val = evaluate_reconstruction_metrics(model, val_loader, device)
        
        # Log results
        record = combo.copy()
        record.update({'MSE': mse_val, 'PSNR': psnr_val, 'SSIM': ssim_val})
        logger.log(record)
        
        del model, train_loader, val_loader
        torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = parser.parse_args()
    main(args.config)