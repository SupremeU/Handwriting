from torch import nn
from torchvision.models.swin_transformer import SwinTransformer

from .style_encoder import MultiScaleFormer


CONTENT_BACKBONE_NAME = "swin_tiny_p2w4_bn"
STYLE_BACKBONE_NAME = "multiscaleformer_style"
CONTENT_EMBED_DIM = 96
CONTENT_FEATURE_DIM = CONTENT_EMBED_DIM * 8
CONTENT_PATCH_SIZE = (2, 2)
CONTENT_WINDOW_SIZE = (4, 4)
CONTENT_DEPTHS = (2, 2, 6, 2)
CONTENT_HEADS = (3, 6, 12, 24)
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


class Content_TR(nn.Module):
    """Swin-Tiny features adapted to 64x64 character images."""

    def __init__(
        self,
        backbone_name=CONTENT_BACKBONE_NAME,
        pretrained_backbone=False,
    ):
        super().__init__()
        if backbone_name != CONTENT_BACKBONE_NAME:
            raise ValueError(f"Unsupported backbone {backbone_name!r}")
        if pretrained_backbone:
            raise ValueError("The score encoder is trained from scratch")
        self.feature_encoder = SwinTransformer(
            patch_size=list(CONTENT_PATCH_SIZE),
            embed_dim=CONTENT_EMBED_DIM,
            depths=list(CONTENT_DEPTHS),
            num_heads=list(CONTENT_HEADS),
            window_size=list(CONTENT_WINDOW_SIZE),
            stochastic_depth_prob=0.1,
            num_classes=1,
        )
        self.feature_encoder.features[0][0] = nn.Conv2d(
            1,
            CONTENT_EMBED_DIM,
            kernel_size=CONTENT_PATCH_SIZE,
            stride=CONTENT_PATCH_SIZE,
        )
        self.feature_encoder.head = nn.Identity()
        self.num_features = CONTENT_FEATURE_DIM

    def forward(self, x):
        return self.feature_encoder(x)


class Content_Cls(nn.Module):
    def __init__(
        self,
        num_classes=3755,
        backbone_name=CONTENT_BACKBONE_NAME,
        pretrained_backbone=False,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.feature_ext = Content_TR(
            backbone_name=backbone_name,
            pretrained_backbone=pretrained_backbone,
        )
        # Batch normalization prevents the pooled Swin features from
        # collapsing to nearly the same vector for every character.
        self.feature_norm = nn.BatchNorm1d(self.feature_ext.num_features)
        self.cls_head = nn.Linear(
            self.feature_ext.num_features, num_classes
        )
        nn.init.xavier_uniform_(self.cls_head.weight)
        nn.init.zeros_(self.cls_head.bias)

    def encode(self, x):
        return self.feature_norm(self.feature_ext(x))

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
        self.feature_ext = _build_multiscaleformer(in_channels=1)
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
