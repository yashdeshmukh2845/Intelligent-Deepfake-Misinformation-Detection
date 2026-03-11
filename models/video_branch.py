import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights

class VideoBranch(nn.Module):
    def __init__(self, pretrained: bool = True, freeze_base: bool = False):
        super(VideoBranch, self).__init__()
        
        # Load Vision Transformer
        if pretrained:
            weights = ViT_B_16_Weights.DEFAULT
            self.vit = vit_b_16(weights=weights)
        else:
            self.vit = vit_b_16()
            
        if freeze_base:
            for param in self.vit.parameters():
                param.requires_grad = False
                
        # Remove the final classification head and replace with identity
        # The hidden dimension for vit_b_16 is 768
        self.embedding_dim = 768
        self.vit.heads = nn.Identity()

    def forward(self, x):
        """
        x: (Batch, Channels=3, Height=224, Width=224)
        Returns: (Batch, 768)
        """
        # (B, 3, 224, 224) -> (B, 768)
        return self.vit(x)
