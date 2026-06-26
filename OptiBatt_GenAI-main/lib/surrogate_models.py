"""Pressure surrogate architecture (U-Net) used to steer guided generation.

Only `TemperatureUNet` and its building blocks are needed to load `best_model.pt`
and predict the pressure field for a design.
"""
import torch
import torch.nn as nn


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_bn=True):
        super().__init__()

        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_bn),
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))

        layers.append(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=not use_bn)
        )
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))

        self.main = nn.Sequential(*layers)
        self.act = nn.ReLU(inplace=True)

        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        return self.act(self.main(x) + self.skip(x))


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_bn=True):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = ResidualConvBlock(in_channels, out_channels, use_bn=use_bn)

    def forward(self, x):
        x = self.pool(x)
        x = self.block(x)
        return x


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, use_bn=True):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.block = ResidualConvBlock(in_channels + skip_channels, out_channels, use_bn=use_bn)

    def forward(self, x, skip):
        x = self.up(x)

        if x.shape[-2:] != skip.shape[-2:]:
            x = torch.nn.functional.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )

        x = torch.cat([x, skip], dim=1)
        x = self.block(x)
        return x


class TemperatureUNet(nn.Module):
    """Encoder-decoder U-Net predicting a per-pixel field from a 256x256 input."""
    def __init__(
        self,
        in_channels=6,
        base_channels=32,
        out_channels=1,
        use_bn=True,
    ):
        super().__init__()

        self.enc1 = ResidualConvBlock(in_channels, base_channels, use_bn=use_bn)           # 256
        self.enc2 = DownBlock(base_channels, base_channels * 2, use_bn=use_bn)             # 128
        self.enc3 = DownBlock(base_channels * 2, base_channels * 4, use_bn=use_bn)         # 64
        self.enc4 = DownBlock(base_channels * 4, base_channels * 8, use_bn=use_bn)         # 32

        self.bottleneck = DownBlock(base_channels * 8, base_channels * 16, use_bn=use_bn)  # 16

        self.dec4 = UpBlock(base_channels * 16, base_channels * 8, base_channels * 8, use_bn=use_bn)
        self.dec3 = UpBlock(base_channels * 8, base_channels * 4, base_channels * 4, use_bn=use_bn)
        self.dec2 = UpBlock(base_channels * 4, base_channels * 2, base_channels * 2, use_bn=use_bn)
        self.dec1 = UpBlock(base_channels * 2, base_channels, base_channels, use_bn=use_bn)

        self.out_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x, return_latent=False):
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        z = self.bottleneck(s4)

        x = self.dec4(z, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)

        y_hat = self.out_conv(x)

        if return_latent:
            return y_hat, z
        return y_hat
