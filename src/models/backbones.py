import torch
import torch.nn as nn
import torchvision.models as models
from einops import rearrange
from timm.models.layers import trunc_normal_
from timm.models.vision_transformer import Block

class ViTEncoder(nn.Module):
    """
    Standard Vision Transformer Encoder for MAE-B Pre-training.
    Outputs a normalized sequence of patch embeddings.
    """
    def __init__(self, in_channels=1, image_size=240, patch_size=16, emb_dim=192, num_layer=12, num_head=3):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, (image_size // patch_size) ** 2 + 1, emb_dim))
        self.patchify = nn.Conv2d(in_channels, emb_dim, patch_size, patch_size)
        
        self.transformer = nn.Sequential(*[Block(emb_dim, num_head) for _ in range(num_layer)])
        self.layer_norm = nn.LayerNorm(emb_dim)
        
        self.init_weight()

    def init_weight(self):
        trunc_normal_(self.cls_token, std=.02)
        trunc_normal_(self.pos_embedding, std=.02)

    def forward(self, img_patches):
        cls_token = self.cls_token.expand(img_patches.shape[0], -1, -1)
        patches = torch.cat([cls_token, img_patches], dim=1)
        patches = patches + self.pos_embedding[:, :(img_patches.shape[1] + 1)]
        return self.layer_norm(self.transformer(patches))


class ViTEncoderWithFeatures(nn.Module):
    """
    Adapted ViT Encoder for Segmentation Fine-Tuning.
    Extracts intermediate feature maps (layers 2, 5, 8, 11) to feed into the UNet Decoder skip connections.
    """
    def __init__(self, in_channels=1, image_size=240, patch_size=16, emb_dim=192, num_layer=12, num_head=3):
        super().__init__()
        self.patch_size = patch_size
        self.pos_embedding = nn.Parameter(torch.zeros(1, (image_size // patch_size) ** 2, emb_dim))
        self.patchify = nn.Conv2d(in_channels, emb_dim, patch_size, patch_size)
        self.transformer_blocks = nn.ModuleList([Block(emb_dim, num_head) for _ in range(num_layer)])
        
        self.init_weight()

    def init_weight(self): 
        trunc_normal_(self.pos_embedding, std=.02)

    def forward(self, img):
        patches = self.patchify(img)
        patches = rearrange(patches, 'b c h w -> b (h w) c')
        patches = patches + self.pos_embedding
        
        features = []
        x = patches
        for i, block in enumerate(self.transformer_blocks):
            x = block(x)
            # Capture intermediate spatial features for skip connections
            if i in [2, 5, 8, 11]: 
                features.append(rearrange(x, 'b (h w) c -> b c h w', h=img.shape[2]//self.patch_size))
        return features


def get_modified_resnet18():
    """
    Instantiates a standard ResNet18 and modifies the stem for 32x32 CIFAR-10 images.
    Removes the final classification layer to act purely as a backbone.
    """
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Identity() 
    return model