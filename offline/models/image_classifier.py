from torch import nn
from torchvision.models import convnext_tiny

from .style_encoder import MultiScaleFormer


CONTENT_BACKBONE_NAME = "convnext_tiny"
STYLE_BACKBONE_NAME = "multiscaleformer_style"
CONVNEXT_FEATURE_DIM = 768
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


def _build_convnext_tiny(in_channels):
    model = convnext_tiny(
        weights=None,
        stochastic_depth_prob=0.1,
    )
    if in_channels != 3:
        stem = nn.Conv2d(
            in_channels,
            96,
            kernel_size=4,
            stride=4,
        )
        nn.init.trunc_normal_(stem.weight, std=0.02)
        nn.init.zeros_(stem.bias)
        model.features[0][0] = stem
    model.classifier[2] = nn.Identity()
    return model


class Content_TR(nn.Module):
    """ConvNeXt-Tiny feature extractor for offline handwriting."""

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
        self.backbone = _build_convnext_tiny(in_channels)
        self.num_features = CONVNEXT_FEATURE_DIM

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
