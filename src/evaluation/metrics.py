import torch
import numpy as np
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import mean_squared_error as mse
from scipy.spatial.distance import directed_hausdorff
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

def evaluate_reconstruction_metrics(model, val_loader, device):
    """Calculates and returns MSE, PSNR, and SSIM for the validation set."""
    model.eval().to(device)
    all_mse, all_psnr, all_ssim = [], [], []

    with torch.no_grad():
        for view1, _, _, _ in tqdm(val_loader, desc="Calculating Reconstruction Metrics", leave=False):
            view1 = view1.to(device)
            # Use view1 for both inputs in eval to bypass augmentation
            recon_img, _, _ = model(view1, view1) 

            # Move to CPU and convert to numpy for scikit-image
            original_imgs = view1.cpu().numpy().squeeze()
            recon_imgs = recon_img.cpu().numpy().squeeze()

            # Handle batch dimension natively
            if original_imgs.ndim == 2:
                original_imgs = [original_imgs]
                recon_imgs = [recon_imgs]

            for orig, recon in zip(original_imgs, recon_imgs):
                # Data range is 1.0 because images are normalized to [0, 1]
                all_mse.append(mse(orig, recon))
                all_psnr.append(psnr(orig, recon, data_range=1.0))
                all_ssim.append(ssim(orig, recon, data_range=1.0))

    avg_mse = np.mean(all_mse)
    avg_psnr = np.mean(all_psnr)
    avg_ssim = np.mean(all_ssim)

    print(f"  Rec Metrics -> MSE: {avg_mse:.6f}, PSNR: {avg_psnr:.4f}, SSIM: {avg_ssim:.4f}")
    return avg_mse, avg_psnr, avg_ssim

def evaluate_segmentation_metrics(model, val_loader, device, num_classes=4):
    """Calculates and returns DSC, IoU, and Hausdorff Distance for the validation set."""
    model.eval().to(device)
    all_dsc, all_iou, all_hd = [[] for _ in range(num_classes - 1)], [[] for _ in range(num_classes - 1)], [[] for _ in range(num_classes - 1)]

    with torch.no_grad():
        for img, true_mask in tqdm(val_loader, desc="Calculating Segmentation Metrics", leave=False):
            img = img.to(device)
            pred_mask = model(img).argmax(dim=1).cpu().numpy()
            true_mask = true_mask.numpy()

            for i in range(pred_mask.shape[0]):
                pred, true = pred_mask[i], true_mask[i]
                # Skip background class (index 0)
                for cls_idx in range(1, num_classes):
                    pred_cls, true_cls = (pred == cls_idx), (true == cls_idx)
                    intersection = np.sum(pred_cls * true_cls)
                    union = np.sum(pred_cls) + np.sum(true_cls)

                    all_dsc[cls_idx-1].append((2. * intersection) / (union + 1e-8))
                    all_iou[cls_idx-1].append(intersection / (union - intersection + 1e-8))

                    if np.any(pred_cls) and np.any(true_cls):
                        pred_points, true_points = np.argwhere(pred_cls), np.argwhere(true_cls)
                        hd = max(directed_hausdorff(pred_points, true_points)[0], directed_hausdorff(true_points, pred_points)[0])
                        all_hd[cls_idx-1].append(hd)
                    elif not np.any(pred_cls) and not np.any(true_cls):
                        all_hd[cls_idx-1].append(0.0)
                    else:
                        all_hd[cls_idx-1].append(np.nan)

    # Aggregate across classes (ignoring NaNs from missing classes in specific slices)
    mean_dsc_per_class = [np.nanmean(c) for c in all_dsc]
    mean_iou_per_class = [np.nanmean(c) for c in all_iou]
    mean_hd_per_class = [np.nanmean(c) for c in all_hd]

    final_dsc = np.nanmean(mean_dsc_per_class)
    final_iou = np.nanmean(mean_iou_per_class)
    final_hd = np.nanmean(mean_hd_per_class)

    print(f"  Seg Metrics -> DSC: {final_dsc:.4f}, IoU: {final_iou:.4f}, HD: {final_hd:.4f}")
    return final_dsc, final_iou, final_hd

def evaluate_classification_metrics(model, test_loader, device):
    """Evaluates Linear Probing metrics on CIFAR-10."""
    print("Evaluating Classification Metrics...")
    model.eval().to(device)
    all_preds, all_targets = [], []
    top1_correct, top5_correct, total = 0, 0, 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)

            # Collect for sklearn metrics
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

            # Top-k calculation
            total += targets.size(0)
            _, pred_top5 = outputs.topk(5, 1, True, True)
            pred_top5 = pred_top5.t()
            correct_k = pred_top5.eq(targets.view(1, -1).expand_as(pred_top5))
            top1_correct += correct_k[:1].reshape(-1).float().sum(0).item()
            top5_correct += correct_k[:5].reshape(-1).float().sum(0).item()

    metrics = {
        'Top-1 Accuracy': top1_correct / total,
        'Top-5 Accuracy': top5_correct / total,
        'Overall Accuracy': accuracy_score(all_targets, all_preds),
        'Macro Precision': precision_score(all_targets, all_preds, average='macro', zero_division=0),
        'Macro Recall': recall_score(all_targets, all_preds, average='macro', zero_division=0),
        'Macro F1-Score': f1_score(all_targets, all_preds, average='macro', zero_division=0)
    }
    
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
        
    return metrics