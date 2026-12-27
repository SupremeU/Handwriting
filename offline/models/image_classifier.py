import sys
from pathlib import Path

from torch import nn


PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from common.litv2 import litv2_small
from .style_encoder import MultiScaleFormer


class Content_TR(nn.Module):
    """LITv2-S feature extractor for 64x64 offline handwriting."""

    def __init__(
        self,
        in_channels=3,
        backbone_name="litv2_s",
        pretrained_backbone=False,
        **_,
    ):
        super().__init__()
        if backbone_name != "litv2_s":
            raise ValueError(
                f"Unsupported backbone {backbone_name!r}; "
                "expected 'litv2_s'"
            )
        self.backbone = litv2_small(
            img_size=64,
            in_channels=in_channels,
            pretrained=pretrained_backbone,
        )
        self.num_features = self.backbone.num_features

    def forward(self, x):
        return self.backbone.forward_features(x)


class Content_Cls(nn.Module):
    def __init__(
        self,
        num_classes=3755,
        in_channels=3,
        backbone_name="litv2_s",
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
        backbone_name="multiscaleformer_style",
        pretrained_backbone=False,
        **_,
    ):
        super().__init__()
        if backbone_name != "multiscaleformer_style":
            raise ValueError(
                f"Unsupported style backbone {backbone_name!r}"
            )
        if pretrained_backbone:
            raise ValueError(
                "The Style Score encoder must be trained independently"
            )
        self.backbone_name = backbone_name
        self.feature_ext = MultiScaleFormer(
            img_size=64,
            in_chans=in_channels,
            num_classes=0,
            depths=[3, 3, 9, 3],
            embed_dims=[96, 192, 384, 512],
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
        self.cls_head = nn.Linear(512, num_classes)
        nn.init.xavier_uniform_(self.cls_head.weight)
        nn.init.zeros_(self.cls_head.bias)

    def encode(self, x):
        return self.feature_ext(x).mean(dim=1)

    def forward_with_features(self, x):
        features = self.encode(x)
        return self.cls_head(features), features

    def forward(self, x):
        return self.cls_head(self.encode(x))
