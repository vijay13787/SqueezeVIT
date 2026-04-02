import torch
import torch.nn as nn
import torch.nn.functional as F
class FireModule(nn.Module):
    def __init__(self, channels):
        super().__init__()

        squeeze = channels // 2

        self.squeeze = nn.Sequential(
            nn.Conv2d(channels, squeeze, kernel_size=1),
            nn.BatchNorm2d(squeeze),
            nn.SiLU()
        )

        self.expand1 = nn.Sequential(
            nn.Conv2d(squeeze, channels // 2, kernel_size=1),
            nn.BatchNorm2d(channels // 2),
            nn.SiLU()
        )

        self.expand3 = nn.Sequential(
            nn.Conv2d(squeeze, channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels // 2),
            nn.SiLU()
        )

    def forward(self, x):
        x = self.squeeze(x)
        return torch.cat([self.expand1(x), self.expand3(x)], dim=1)
class TransformerEncoder(nn.Module):
    def __init__(self, dim=64, heads=4):
        super().__init__()

        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.mlp(x))
        return x
class TranslutionBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.patch_size = 4

        # //Fire modules (no channel change)//
        self.fire1 = FireModule(in_channels)
        self.fire2 = FireModule(in_channels)

        # //Channel reduction before transformer
        self.embed_conv = nn.Conv2d(in_channels, 64, kernel_size=1)

        # 4 Transformer layers
        self.transformers = nn.Sequential(
            TransformerEncoder(64, 4),
            TransformerEncoder(64, 4),
            TransformerEncoder(64, 4),
            TransformerEncoder(64, 4),
        )

        # Fusion conv
        self.fuse_conv = nn.Conv2d(64 + in_channels, in_channels, kernel_size=1)

        # Final Fire module
        self.fire_out = FireModule(in_channels)

    def forward(self, x):
        B, C, H, W = x.shape

        # Local features
        x_local = self.fire1(x)
        x_local = self.fire2(x)

        # Reduce channels
        x_embed = self.embed_conv(x_local)  # (B, 64, H, W)

        # Patch extraction
        p = self.patch_size
        assert H % p == 0 and W % p == 0, "Image size must be divisible by patch size"

        patches = x_embed.unfold(2, p, p).unfold(3, p, p)
        B, D, Hp, Wp, _, _ = patches.shape

        # Convert to tokens
        tokens = patches.contiguous().view(B, D, Hp * Wp, p * p)
        tokens = tokens.mean(-1).transpose(1, 2)  # (B, N, D)

        # Transformer
        tokens = self.transformers(tokens)

        # Back to feature map
        tokens = tokens.transpose(1, 2).view(B, D, Hp, Wp)

        # Upsample
        tokens = F.interpolate(tokens, size=(H, W), mode='bilinear', align_corners=False)

        # Fusion
        x = torch.cat([x, tokens], dim=1)
        x = self.fuse_conv(x)

        x = self.fire_out(x)

        return x
class SqueezeViT(nn.Module):
    def __init__(self, num_classes=14):
        super().__init__()

        # Stem: 1 → 3
        self.stem = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(3),
            nn.SiLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # Stage 1: 3 → 128 + 4 Fire modules
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),

            FireModule(128),
            FireModule(128),
            FireModule(128),
            FireModule(128),

            nn.MaxPool2d(3, stride=2, padding=1)
        )

        # Stage 2: Translution
        self.stage2 = TranslutionBlock(128)

        # Stage 3: 128 → 256 + 1 Fire module
        self.stage3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.SiLU(),

            FireModule(256),

            nn.MaxPool2d(3, stride=2, padding=1)
        )

        # Head
        self.head = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.SiLU()
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)

        x = self.pool(x)
        x = x.view(x.size(0), -1)

        return x

if __name__ == "__main__":
    model = SqueezeViT()

    print("Total Parameters:", sum(p.numel() for p in model.parameters()))

    x = torch.randn(1, 1, 224, 224)
    y = model(x)

    print("Output shape:", y.shape)
