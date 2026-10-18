import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class CustomUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=4):
        super().__init__()
        # Loads a world-class UNet with ResNet34 pre-trained weights
        self.model = smp.Unet(
            encoder_name="resnet34", 
            encoder_weights="imagenet", 
            in_channels=in_channels, 
            classes=out_channels,
        )

    def forward(self, x):
        return self.model(x)