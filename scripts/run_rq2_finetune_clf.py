import os
import yaml
import time
import torch
import argparse
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Import from source modules
from src.models.backbones import get_modified_resnet18
from src.models.mae_b import LinearProbingModel
from src.training.finetune_clf import train_linear_probe
from src.evaluation.metrics import evaluate_classification_metrics
from src.utils.logger import CSVLogger

# Try to import thop for hardware profiling (matches notebook 4 behavior)
try:
    import thop
    HAS_THOP = True
except ImportError:
    HAS_THOP = False

def main(config_path):
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config['device'] = device
    logger = CSVLogger(config['output_csv'])
    
    print(f"Starting RQ2 Linear Probing on CIFAR-10 using {device.upper()}...")
    
    # Data Preparation (CIFAR-10)
    lp_train_transform = transforms.Compose([
        transforms.RandomResizedCrop(32),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    lp_test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    # Download=True ensures it fetches safely if not present in ./data
    train_ds = datasets.CIFAR10(root='./data', train=True, download=True, transform=lp_train_transform)
    test_ds = datasets.CIFAR10(root='./data', train=False, download=True, transform=lp_test_transform)

    train_loader = DataLoader(train_ds, batch_size=config['lp_batch_size'], shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=config['lp_batch_size'], shuffle=False, num_workers=4, pin_memory=True)
    
    # Model Setup
    print(f"Loading pretrained backbone from: {config['pretrained_model_path']}")
    backbone = get_modified_resnet18()
    
    # Load the pretrained weights
    if os.path.exists(config['pretrained_model_path']):
        backbone.load_state_dict(torch.load(config['pretrained_model_path'], map_location=device))
    else:
        print(f"WARNING: Pretrained model not found at {config['pretrained_model_path']}. Initializing with random weights for debugging.")
        
    # The LinearProbingModel automatically freezes the backbone upon initialization
    model = LinearProbingModel(backbone, num_classes=config['num_classes']).to(device)
    
    # Training (Linear Probing)
    # The train_linear_probe function uses SGD with momentum, specifically targeting only model.fc.parameters()
    model = train_linear_probe(model, train_loader, config)
    
    # Evaluation
    metrics = evaluate_classification_metrics(model, test_loader, device)
    
    # Lightweight Hardware Profiling (GFLOPs, Params, Latency)
    print("Profiling Model Hardware Efficiency...")
    dummy_input = torch.randn(1, 3, 32, 32).to(device)
    
    params_m = 0
    gflops = 0
    if HAS_THOP:
        macs, params = thop.profile(model, inputs=(dummy_input,), verbose=False)
        gflops = macs / 1e9
        params_m = params / 1e6
    else:
        print("THOP not installed. Skipping GFLOPs calculation.")
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        
    # Latency Measurement via CUDA Events
    if torch.cuda.is_available():
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        timings = np.zeros((100, 1))

        with torch.no_grad():
            for _ in range(50):  # Warm-up phase
                _ = model(dummy_input)
            for rep in range(100): # Measurement phase
                starter.record()
                _ = model(dummy_input)
                ender.record()
                torch.cuda.synchronize()
                timings[rep] = starter.elapsed_time(ender)

        latency_ms = np.mean(timings)
    else:
        latency_ms = 0.0
        print("CUDA not available. Skipping exact latency calculation.")
    
    # Append profiling data to the metrics dictionary
    metrics['Model Name'] = 'MAE-BYOL_ResNet18'
    metrics['Params (M)'] = params_m
    metrics['GFLOPs'] = gflops
    metrics['Latency (ms)'] = latency_ms
    
    # Log Results
    logger.log(metrics)
    print(f"\nResults successfully logged to {config['output_csv']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = parser.parse_args()
    main(args.config)