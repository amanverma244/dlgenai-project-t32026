import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class DoubleConv(nn.Module):
    """
    Standard double convolution block: (Conv -> BN -> ReLU) * 2
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layers(x)

class ScratchUNet(nn.Module):
    """
    Custom 3-level U-Net architecture built from scratch with random weight initialization.
    Designed for the mandatory baseline from-scratch model experiment.
    Features:
    - 3-level encoder (16 -> 32 -> 64 filters)
    - Bottleneck (128 filters)
    - Bilinear upsampling decoder with skip connections
    - Dual output heads: pixel segmentation head + image-level defect presence head
    """
    def __init__(self, in_channels=3, classes=4):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)
        self.bottleneck = DoubleConv(64, 128)
        self.pool = nn.MaxPool2d(2)

        self.dec3 = DoubleConv(128 + 64, 64)
        self.dec2 = DoubleConv(64 + 32, 32)
        self.dec1 = DoubleConv(32 + 16, 16)

        self.seg_head = nn.Conv2d(16, classes, 1)
        self.presence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(128, classes)
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        bottleneck = self.bottleneck(self.pool(e3))

        up = lambda a, b: nn.functional.interpolate(a, size=b.shape[-2:], mode='bilinear', align_corners=False)
        d3 = self.dec3(torch.cat([up(bottleneck, e3), e3], dim=1))
        d2 = self.dec2(torch.cat([up(d3, e2), e2], dim=1))
        d1 = self.dec1(torch.cat([up(d2, e1), e1], dim=1))

        return self.seg_head(d1), self.presence_head(bottleneck)

def build_segmentation_model(arch='UnetPlusPlus', encoder='efficientnet-b3', pretrained=True, in_channels=3, classes=4):
    """
    Builds transfer-learning segmentation models via segmentation_models_pytorch.
    Configurations:
    1. UnetPlusPlus with EfficientNet-B3 encoder + scSE attention + auxiliary classifier.
    2. DeepLabV3Plus with ResNet34 encoder + ASPP + auxiliary classifier.
    """
    kwargs = dict(
        encoder_name=encoder,
        encoder_weights='imagenet' if pretrained else None,
        in_channels=in_channels,
        classes=classes,
        activation=None,
        aux_params=dict(pooling='avg', dropout=0.2, activation=None, classes=classes)
    )
    if arch == 'UnetPlusPlus':
        kwargs['decoder_attention_type'] = 'scse'

    model_fn = getattr(smp, arch)
    return model_fn(**kwargs)
