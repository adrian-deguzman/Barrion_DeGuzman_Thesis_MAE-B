import os
import glob
import torch
import torch.nn.functional as F
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from einops import rearrange, repeat

from src.models.mae_b import take_indexes

class BrainInferenceDataset(torch.utils.data.Dataset):
    """
    Dataset loader specifically for inference and visualization.
    Loads both the normalized T2 image and the Ground Truth Segmentation Mask.
    """
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.patients = sorted([p for p in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, p))])
        self.data_cache = {}
        self.samples = []

        print(f"Indexing {len(self.patients)} patients for inference...")
        for patient in self.patients:
            p_dir = os.path.join(self.root_dir, patient)
            try:
                # Load T2
                t2_path = glob.glob(os.path.join(p_dir, "*t2.nii*"))[0]
                t2_img = nib.as_closest_canonical(nib.load(t2_path)).get_fdata().astype(np.float32)
                t2_img = (t2_img - t2_img.min()) / (t2_img.max() - t2_img.min() + 1e-8)

                # Load Seg
                seg_path = glob.glob(os.path.join(p_dir, "*seg.nii*"))[0]
                seg_mask = nib.as_closest_canonical(nib.load(seg_path)).get_fdata().astype(np.int64)
                seg_mask[seg_mask == 4] = 3 # Map label 4 (Enhancing Tumor) to 3

                self.data_cache[patient] = {'t2': t2_img, 'seg': seg_mask}

                # Store indices for slices that contain valid brain data
                for i in range(20, min(135, t2_img.shape[2]), 1):
                    self.samples.append((patient, i))

            except Exception as e:
                print(f"Error loading {patient}: {e}")

    def __len__(self):
        return len(self.samples)

    def get_patient_data(self, patient_id, slice_idx):
        if patient_id not in self.data_cache:
            raise ValueError(f"Patient ID '{patient_id}' not found in dataset cache.")
        data = self.data_cache[patient_id]
        
        # Format for direct model input (1, 1, H, W)
        t2 = torch.tensor(data['t2'][:, :, slice_idx]).float().unsqueeze(0).unsqueeze(0)
        seg = torch.tensor(data['seg'][:, :, slice_idx]).long().unsqueeze(0) 
        return t2, seg

@torch.no_grad()
def generate_inference_reconstruction(model, view1, mask_ratio, patch_size=16):
    """
    Generates the exact spatial mask map associated with the reconstructed image 
    for flawless visualization outside of the training loop.
    """
    patches_v1 = model.online_encoder.patchify(view1)
    patches_v1 = rearrange(patches_v1, 'b c h w -> b (h w) c')

    num_patches = patches_v1.shape[1]
    num_visible = int(num_patches * (1 - mask_ratio))

    # Generate random mask
    rand_indices = torch.rand(patches_v1.shape[0], num_patches, device=view1.device).argsort(dim=1)
    visible_indices, backward_indices = rand_indices[:, :num_visible], rand_indices.argsort(dim=1)

    # Generate Mask Image map (1 = masked/dropped, 0 = kept)
    mask = torch.ones(patches_v1.shape[0], num_patches, device=view1.device)
    mask.scatter_(1, visible_indices, 0)
    
    mask_img = rearrange(mask, 'b (h w) -> b 1 h w', h=view1.shape[-1]//patch_size)
    mask_img = F.interpolate(mask_img.float(), size=view1.shape[-2:])

    # Reconstruct
    visible_patches = take_indexes(patches_v1, visible_indices)
    online_features = model.online_encoder(visible_patches)
    recon_img = model.mae_decoder(online_features, backward_indices)

    return recon_img, mask_img

def visualize_patient_analysis(inference_ds, patient_id_index, slice_offset, mae_model, seg_model, config):
    """
    Main function to generate the 5-column plot combining Recon and Seg.
    """
    device = config['device']
    patient_id = inference_ds.patients[patient_id_index]
    
    try:
        img_tensor, seg_tensor_gt = inference_ds.get_patient_data(patient_id, slice_offset)
        img_tensor = img_tensor.to(device)
    except Exception as e:
        print(f"Could not load slice {slice_offset} for patient {patient_id}. Error: {e}")
        return

    mae_model.eval()
    seg_model.eval()

    with torch.no_grad():
        # MAE-BYOL Inference (Reconstruction)
        recon_img, mask = generate_inference_reconstruction(
            mae_model, img_tensor, config['mask_ratio'], config['patch_size']
        )

        original_np = img_tensor.cpu().squeeze().numpy()
        mask_np = mask.cpu().squeeze().numpy()
        recon_np = recon_img.cpu().squeeze().numpy()

        # Masked Input: Show gray (0.5) where mask is 1
        masked_view = original_np * (1 - mask_np) + 0.5 * mask_np

        # Reconstructed View: Paste prediction into masked area, keep original elsewhere
        recon_view = recon_np * mask_np + original_np * (1 - mask_np)

        # Segmentation Inference
        seg_logits = seg_model(img_tensor)
        seg_pred = torch.argmax(seg_logits, dim=1).cpu().squeeze().numpy()
        seg_gt = seg_tensor_gt.cpu().squeeze().numpy()

    # Plotting Engine
    fig, axes = plt.subplots(1, 5, figsize=(20, 5))
    fig.suptitle(f"MAE-B Inference | Patient: {patient_id} | Slice: {slice_offset}", fontsize=16, weight='bold')

    def clean_ax(ax, title):
        ax.set_title(title, fontsize=12)
        ax.axis('off')

    axes[0].imshow(original_np, cmap='gray')
    clean_ax(axes[0], "1. Original Input")

    axes[1].imshow(masked_view, cmap='gray', vmin=0, vmax=1)
    clean_ax(axes[1], f"2. Masked Input ({int(config['mask_ratio']*100)}%)")

    axes[2].imshow(recon_view, cmap='gray')
    clean_ax(axes[2], "3. MAE-B Reconstruction")

    # Unified segmentation overlays
    colors = ['black', 'red', 'limegreen', 'blue']
    cmap_seg = ListedColormap(colors)

    axes[3].imshow(original_np, cmap='gray')
    axes[3].imshow(seg_gt, cmap=cmap_seg, alpha=0.5, vmin=0, vmax=3)
    clean_ax(axes[3], "4. Ground Truth Seg")

    axes[4].imshow(original_np, cmap='gray')
    axes[4].imshow(seg_pred, cmap=cmap_seg, alpha=0.5, vmin=0, vmax=3)
    clean_ax(axes[4], "5. Predicted Seg")

    # Legend 
    legend_elements = [
        Patch(facecolor='red', label='NCR/NET'),
        Patch(facecolor='limegreen', label='Edema'),
        Patch(facecolor='blue', label='Enhancing Tumor')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.05))

    plt.tight_layout()
    plt.show()