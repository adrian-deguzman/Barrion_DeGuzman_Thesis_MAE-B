import os
import yaml
import torch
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
    
    # Pre-load base weights
    pretrained_dict = torch.load(config['pretrained_model_path'], map_location=device)
    
    print("Starting RQ3 Generalization Analysis...")
    
    for dataset_info in config['datasets']:
        dataset_name = dataset_info['name']
        dataset_root = dataset_info['path']
        
        all_patients = [p for p in os.listdir(dataset_root) if not p.startswith(".")]
        train_patients, val_patients = all_patients[:int(0.8*len(all_patients))], all_patients[int(0.8*len(all_patients)):]
        
        for bs in config['batch_size']:
            print(f"\n=== Evaluating {dataset_name} at Batch Size: {bs} ===")
            
            run_config = config.copy()
            run_config['batch_size'] = bs
            run_config['lr'] = 1e-4  # Fixed standard LR for generalization baseline testing
            run_config['seg_model_path'] = f"temp_models/{dataset_name}_seg_bs{bs}.pt"
            
            train_ds = BrainSegmentationDataset(dataset_root, train_patients, transform=SegmentationAugmentations())
            val_ds = BrainSegmentationDataset(dataset_root, val_patients, transform=None)
            
            train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=4)
            val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=4)
            
            encoder = ViTEncoderWithFeatures(emb_dim=config['emb_dim'])
            
            # Map weights to encoder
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
            
            decoder = UNetDecoder(emb_dim=config['emb_dim'], num_classes=4)
            model = ViT_UNet(encoder, decoder).to(device)
            
            # Train and Eval
            train_segmentation(model, train_loader, run_config)
            model.load_state_dict(torch.load(run_config['seg_model_path']))
            dsc, iou, hd = evaluate_segmentation_metrics(model, val_loader, device)
            
            # Log
            logger.log({'Dataset': dataset_name, 'Batch Size': bs, 'DSC': dsc, 'IoU': iou, 'HD': hd})
            
            del model, encoder, decoder, train_loader, val_loader
            torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)