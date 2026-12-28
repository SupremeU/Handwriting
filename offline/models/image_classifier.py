import torch
from torch import nn

from .style_encoder import DropPath, Mlp, MultiScaleFormer


CONTENT_BACKBONE_NAME = "vit_s8"
STYLE_BACKBONE_NAME = "multiscaleformer_style"
VIT_FEATURE_DIM = 384
STYLE_FEATURE_DIM = 512


def _build_multiscaleformer(in_channels):
    return MultiScaleFormer(
        img_size=64,
        in_chans=in_channels,
        num_classes=0,
        depths=[3, 3, 9, 3],
        embed_dims=[96, 192, 384, STYLE_FEATURE_DIM],
        num_heads=[3, 6, 10, 12],
        attention_heads=(
            [1] * 3
            + [3] * 3
            + [7] * 5
            + [9] * 4
            + [11] * 3
        ),
        use_layer_scale=True,
        layer_scale_init_value=1e-6,
    )


class _ViTBlock(nn.Module):
    def __init__(self, drop_path):
        super().__init__()
        self.norm1 = nn.LayerNorm(VIT_FEATURE_DIM)
        self.attention = nn.MultiheadAttention(
            VIT_FEATURE_DIM,
            num_heads=6,
            dropout=0.0,
            bias=True,
            batch_first=True,
        )
        self.drop_path1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(VIT_FEATURE_DIM)
        self.mlp = Mlp(
            VIT_FEATURE_DIM,
            VIT_FEATURE_DIM * 4,
            act_layer=nn.GELU,
            drop=0.0,
        )
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x):
        normalized = self.norm1(x)
        attended = self.attention(
            normalized, normalized, normalized, need_weights=False
        )[0]
        x = x + self.drop_path1(attended)
        return x + self.drop_path2(self.mlp(self.norm2(x)))


class _ViTSmallPatch8(nn.Module):
    """ViT-S/8 for 64x64 handwriting images."""

    def __init__(self, in_channels):
        super().__init__()
        self.patch_embed = nn.Conv2d(
            in_channels,
            VIT_FEATURE_DIM,
            kernel_size=8,
            stride=8,
        )
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, VIT_FEATURE_DIM)
        )
        self.pos_embed = nn.Parameter(
            torch.zeros(1, 65, VIT_FEATURE_DIM)
        )
        drop_path_rates = torch.linspace(0, 0.1, 12).tolist()
        self.blocks = nn.ModuleList(
            [_ViTBlock(rate) for rate in drop_path_rates]
        )
        self.norm = nn.LayerNorm(VIT_FEATURE_DIM)
        self.apply(self._init_weights)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.shape[-2:] != (64, 64):
            raise ValueError(f"ViT-S/8 expects 64x64 input, got {x.shape}")
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 0]


class Content_TR(nn.Module):
    """ViT-S/8 feature extractor for offline handwriting."""

    def __init__(
        self,
        in_channels=3,
        backbone_name=CONTENT_BACKBONE_NAME,
        pretrained_backbone=False,
        **_,
    ):
        super().__init__()
        if backbone_name != CONTENT_BACKBONE_NAME:
            raise ValueError(f"Unsupported backbone {backbone_name!r}")
        if pretrained_backbone:
            raise ValueError("The score encoder is trained from scratch")
        self.backbone = _ViTSmallPatch8(in_channels)
        self.num_features = VIT_FEATURE_DIM

    def forward(self, x):
        return self.backbone(x)


class Content_Cls(nn.Module):
    def __init__(
        self,
        num_classes=3755,
        in_channels=3,
        backbone_name=CONTENT_BACKBONE_NAME,
        pretrained_backbone=False,
        **kwargs,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.feature_ext = Content_TR(
            in_channels=in_channels,
            backbone_name=backbone_name,
            pretrained_backbone=pretrained_backbone,
            **kwargs,
        )
        self.cls_head = nn.Linear(
            self.feature_ext.num_features, num_classes
        )
        nn.init.trunc_normal_(self.cls_head.weight, std=0.02)
        nn.init.zeros_(self.cls_head.bias)

    def encode(self, x):
        return self.feature_ext(x)

    def forward_with_features(self, x):
        features = self.encode(x)
        return self.cls_head(features), features

    def forward(self, x):
        return self.cls_head(self.encode(x))


class Style_Cls(nn.Module):
    """Independent writer classifier using the main style architecture."""

    def __init__(
        self,
        num_classes=1080,
        in_channels=3,
        backbone_name=STYLE_BACKBONE_NAME,
        pretrained_backbone=False,
        **_,
    ):
        super().__init__()
        if backbone_name != STYLE_BACKBONE_NAME:
            raise ValueError(
                f"Unsupported style backbone {backbone_name!r}"
            )
        if pretrained_backbone:
            raise ValueError(
                "The Style Score encoder must be trained independently"
            )
        self.backbone_name = backbone_name
        self.feature_ext = _build_multiscaleformer(in_channels)
        self.cls_head = nn.Linear(STYLE_FEATURE_DIM, num_classes)
        nn.init.xavier_uniform_(self.cls_head.weight)
        nn.init.zeros_(self.cls_head.bias)

    def encode(self, x):
        return self.feature_ext(x).mean(dim=1)

    def forward_with_features(self, x):
        features = self.encode(x)
        return self.cls_head(features), features

    def forward(self, x):
        return self.cls_head(self.encode(x))
