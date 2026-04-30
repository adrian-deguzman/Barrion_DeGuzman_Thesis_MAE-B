import os
import yaml
import torch
import itertools
import argparse
from collections import OrderedDict
from torch.utils.data import DataLoader

from src.data.datasets import BrainSegmentationDataset
from src.data.transforms import SegmentationAugmentations
from src.models.backbones import ViTEncoderWithFeatures
from src.models.mae_b import UNetDecoder, ViT_UNet
from src.training.finetune_seg import train_segmentation
from src.evaluation.metrics import evaluate_segmentation_metrics
from src.utils.logger import CSVLogger

def main(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config['device'] = device
    logger = CSVLogger(config['output_csv'])
    
    grid_keys = ['batch_size', 'weight_decay']
    combinations = [dict(zip(grid_keys, v)) for v in itertools.product(config['batch_size'], config['weight_decay'])]
    
    dataset_root = "data/raw/brats_2018"
    all_patients = [p for p in os.listdir(dataset_root) if not p.startswith(".")]
    train_patients, val_patients = all_patients[:int(0.8*len(all_patients))], all_patients[int(0.8*len(all_patients)):]
    
    print(f"Starting RQ2 Segmentation Finetuning with {len(combinations)} configurations.")
    
    for idx, combo in enumerate(combinations):
        bs = combo['batch_size']
        wd = combo['weight_decay']
        
        # Dynamic LR calculation per research parameters
        dynamic_lr = 1.5e-4 * (bs / 256.0)
        
        print(f"\n=== Config {idx+1}: BS={bs}, WD={wd}, LR={dynamic_lr:.2e} ===")
        
        run_config = config.copy()
        run_config.update({'batch_size': bs, 'weight_decay': wd, 'lr': dynamic_lr})
        run_config['seg_model_path'] = f"temp_models/seg_bs{bs}_wd{wd}.pt"
        
        train_ds = BrainSegmentationDataset(dataset_root, train_patients, transform=SegmentationAugmentations())
        val_ds = BrainSegmentationDataset(dataset_root, val_patients, transform=None)
        
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=4)
        
        # Initialize Architecture
        encoder = ViTEncoderWithFeatures(emb_dim=config['emb_dim'])
        
        # Load Pretrained Weights
        pretrained_dict = torch.load(config['pretrained_model_path'], map_location=device)
        encoder_state_dict = OrderedDict()
        for k, v in pretrained_dict.items():
            if k.startswith('online_encoder.'):
                new_key = k.replace('online_encoder.', '')
                if new_key == 'pos_embedding' and v.shape != encoder.pos_embedding.shape:
                    encoder_state_dict[new_key] = v[:, 1:, :]
                    continue
                if 'cls_token' not in new_key:
                    if 'transformer.' in new_key: new_key = new_key.replace('transformer.', 'transformer_blocks.')
                    encoder_state_dict[new_key] = v
        encoder.load_state_dict(encoder_state_dict, strict=False)
        
        decoder = UNetDecoder(emb_dim=config['emb_dim'], num_classes=config['num_classes'])
        model = ViT_UNet(encoder, decoder).to(device)
        
        # Train & Evaluate
        train_segmentation(model, train_loader, run_config)
        model.load_state_dict(torch.load(run_config['seg_model_path']))
        dsc, iou, hd = evaluate_segmentation_metrics(model, val_loader, device)
        
        # Log
        logger.log({'Batch Size': bs, 'Weight Decay': wd, 'LR': dynamic_lr, 'DSC': dsc, 'IoU': iou, 'HD': hd})
        
        del model, encoder, decoder, train_loader, val_loader
        torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)