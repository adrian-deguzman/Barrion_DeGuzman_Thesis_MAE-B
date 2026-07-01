import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat, rearrange
from einops.layers.torch import Rearrange
from timm.models.layers import trunc_normal_
from timm.models.vision_transformer import Block

from .backbones import ViTEncoder, get_modified_resnet18

def take_indexes(sequences, indexes):
    """Utility to gather specific sequences based on indices."""
    return torch.gather(sequences, 1, repeat(indexes, 'b t -> b t c', c=sequences.shape[-1]))

class MAEDecoder(nn.Module):
    def __init__(self, out_channels=1, image_size=240, patch_size=16, emb_dim=192, num_layer=4, num_head=3):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, (image_size // patch_size) ** 2 + 1, emb_dim))
        self.transformer = nn.Sequential(*[Block(emb_dim, num_head) for _ in range(num_layer)])
        self.head = nn.Linear(emb_dim, out_channels * patch_size ** 2)
        self.patch2img = Rearrange('b (h w) (c p1 p2) -> b c (h p1) (w p2)', p1=patch_size, p2=patch_size, h=image_size//patch_size)
        self.init_weight()

    def init_weight(self):
        trunc_normal_(self.mask_token, std=.02)
        trunc_normal_(self.pos_embedding, std=.02)

    def forward(self, features, backward_indexes):
        num_patches_total = self.pos_embedding.shape[1] - 1
        num_visible = features.shape[1] - 1
        mask_tokens = self.mask_token.expand(features.shape[0], num_patches_total - num_visible, -1)
        
        full_sequence = torch.cat([features[:, 1:], mask_tokens], dim=1)
        full_sequence = take_indexes(full_sequence, backward_indexes)
        full_sequence_with_cls = torch.cat([features[:, :1], full_sequence], dim=1)
        
        decoded_features = self.transformer(full_sequence_with_cls + self.pos_embedding)[:, 1:]
        return self.patch2img(self.head(decoded_features))

class Projector(nn.Module):
    def __init__(self, in_dim, hidden_dim=512, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), 
            nn.BatchNorm1d(hidden_dim), 
            nn.ReLU(True), 
            nn.Linear(hidden_dim, out_dim)
        )
    def forward(self, x): return self.net(x)

class Predictor(nn.Module):
    def __init__(self, in_dim, hidden_dim=512, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), 
            nn.BatchNorm1d(hidden_dim), 
            nn.ReLU(True), 
            nn.Linear(hidden_dim, out_dim)
        )
    def forward(self, x): return self.net(x)

# CORE PRE-TRAINING ARCHITECTURES

class MAE_BYOL(nn.Module):
    """
    ViT-based MAE-B Architecture for BraTS-2018 MRI Pre-training.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.mask_ratio = config['mask_ratio']
        
        # Instantiate base architecture
        self.online_encoder = ViTEncoder(**{k: v for k, v in config.items() if k in ViTEncoder.__init__.__code__.co_varnames})
        self.mae_decoder = MAEDecoder(**{k: v for k, v in config.items() if k in MAEDecoder.__init__.__code__.co_varnames})
        self.projector = Projector(in_dim=config['emb_dim'], out_dim=config['projection_size'])
        self.predictor = Predictor(in_dim=config['projection_size'], out_dim=config['projection_size'])
        
        # Initialize target networks
        self.target_encoder = copy.deepcopy(self.online_encoder)
        self.target_projector = copy.deepcopy(self.projector)
        self.set_requires_grad(self.target_encoder, False)
        self.set_requires_grad(self.target_projector, False)

    def set_requires_grad(self, model, val):
        for p in model.parameters(): 
            p.requires_grad = val

    @torch.no_grad()
    def _update_target_network(self):
        m = self.config['m']
        for online, target in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            target.data = target.data * m + online.data * (1. - m)
        for online, target in zip(self.projector.parameters(), self.target_projector.parameters()):
            target.data = target.data * m + online.data * (1. - m)

    def forward(self, view1, view2):
        patches_v1 = self.online_encoder.patchify(view1)
        patches_v1 = rearrange(patches_v1, 'b c h w -> b (h w) c')
        
        num_visible = int(patches_v1.shape[1] * (1 - self.mask_ratio))
        rand_indices = torch.rand(patches_v1.shape[0], patches_v1.shape[1], device=view1.device).argsort(dim=1)
        visible_indices, backward_indices = rand_indices[:, :num_visible], rand_indices.argsort(dim=1)
        
        visible_patches = take_indexes(patches_v1, visible_indices)
        online_features = self.online_encoder(visible_patches)
        recon_img = self.mae_decoder(online_features, backward_indices)
        online_pred = self.predictor(self.projector(online_features[:, 0]))
        
        with torch.no_grad():
            patches_v2 = self.target_encoder.patchify(view2)
            patches_v2 = rearrange(patches_v2, 'b c h w -> b (h w) c')
            target_proj = self.target_projector(self.target_encoder(patches_v2)[:, 0])
            
        return recon_img, online_pred, target_proj.detach()


class MAE_BYOL_CNN(nn.Module):
    """
    CNN-based MAE-B Architecture using ResNet18 for CIFAR-10 Pre-training.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.mask_ratio = config['mask_ratio']

        self.online_encoder = get_modified_resnet18()
        self.target_encoder = copy.deepcopy(self.online_encoder)

        # Simple MAE Decoder to reconstruct 32x32 images from 512-dim feature
        self.mae_decoder = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(True),
            nn.Linear(1024, 3 * 32 * 32)
        )

        self.projector = Projector(in_dim=512, out_dim=config['projection_size'])
        self.predictor = Predictor(in_dim=config['projection_size'], out_dim=config['projection_size'])
        self.target_projector = copy.deepcopy(self.projector)

        # Freeze target networks
        for p in self.target_encoder.parameters(): p.requires_grad = False
        for p in self.target_projector.parameters(): p.requires_grad = False

    @torch.no_grad()
    def _update_target_network(self):
        m = self.config['m']
        for o, t in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            t.data = t.data * m + o.data * (1. - m)
        for o, t in zip(self.projector.parameters(), self.target_projector.parameters()):
            t.data = t.data * m + o.data * (1. - m)

    def forward(self, view1, view2):
        B, C, H, W = view1.shape

        # Pixel-space masking for view1 (simulating MAE patches for CNN)
        mask = torch.rand(B, 1, 4, 4, device=view1.device) > self.mask_ratio
        mask = F.interpolate(mask.float(), size=(32, 32), mode='nearest')
        view1_masked = view1 * mask

        online_features = self.online_encoder(view1_masked)
        recon_img = self.mae_decoder(online_features).view(B, C, H, W)
        online_pred = self.predictor(self.projector(online_features))

        with torch.no_grad():
            target_proj = self.target_projector(self.target_encoder(view2))

        return recon_img, online_pred, target_proj.detach()

# DOWNSTREAM FINE-TUNING ARCHITECTURES

class UNetDecoder(nn.Module):
    """
    Cascading Up-Conv blocks for semantic segmentation.
    Receives skip connections from the ViTEncoderWithFeatures.
    """
    def __init__(self, emb_dim=192, num_classes=4):
        super().__init__()
        self.upconv1 = nn.ConvTranspose2d(emb_dim, 512, kernel_size=2, stride=2)
        self.dec_block1 = self._make_block(emb_dim + 512, 512)
        self.upconv2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec_block2 = self._make_block(emb_dim + 256, 256)
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec_block3 = self._make_block(emb_dim + 128, 128)
        self.final_up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, num_classes, kernel_size=1)
        )

    def _make_block(self, i, o):
        return nn.Sequential(
            nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), 
            nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)
        )

    def forward(self, features):
        f1, f2, f3, f4 = features
        x = self.upconv1(f4)
        x = torch.cat([x, F.interpolate(f3, size=x.shape[2:])], dim=1)
        x = self.dec_block1(x)
        
        x = self.upconv2(x)
        x = torch.cat([x, F.interpolate(f2, size=x.shape[2:])], dim=1)
        x = self.dec_block2(x)
        
        x = self.upconv3(x)
        x = torch.cat([x, F.interpolate(f1, size=x.shape[2:])], dim=1)
        x = self.dec_block3(x)
        
        return self.final_up(x)


class ViT_UNet(nn.Module):
    """Full Segmentation Architecture integrating ViT Encoder and UNet Decoder."""
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        
    def forward(self, x): 
        return self.decoder(self.encoder(x))


class LinearProbingModel(nn.Module):
    """Linear classifier wrapper for frozen ResNet18 backbone."""
    def __init__(self, backbone, num_classes=10):
        super().__init__()
        self.backbone = backbone
        for param in self.backbone.parameters():
            param.requires_grad = False # Freeze backbone
        self.fc = nn.Linear(512, num_classes) # ResNet18 outputs 512

    def forward(self, x):
        features = self.backbone(x)
        return self.fc(features)