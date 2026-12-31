import torch
from torch import nn
from torchvision import models

from .style_encoder import MultiScaleFormer


CONTENT_BACKBONE_NAME = "resnet50"
STYLE_BACKBONE_NAME = "multiscaleformer_style"
CONTENT_FEATURE_DIM = 512
RESNET_FEATURE_DIM = 2048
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
    """ResNet50 spatial features followed by a Transformer encoder."""

    def __init__(
        self,
        d_model=CONTENT_FEATURE_DIM,
        nhead=8,
        num_encoder_layers=3,
        dim_feedforward=2048,
        dropout=0.1,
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
        backbone = models.resnet50(weights=None)
        if in_channels == 3:
            input_conv = backbone.conv1
        else:
            input_conv = nn.Conv2d(
                in_channels,
                64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            )
        backbone_layers = list(backbone.children())[1:-2]
        backbone_layers[2] = nn.Identity()
        self.feature_encoder = nn.Sequential(
            input_conv,
            *backbone_layers,
        )
        self.projection = nn.Linear(RESNET_FEATURE_DIM, d_model)
        self.position = nn.Embedding(512, d_model)
        self.position_dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            norm_first=True,
            batch_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.num_features = d_model

    def forward(self, x):
        x = self.feature_encoder(x)
        x = x.flatten(2).permute(2, 0, 1)
        x = self.projection(x)
        positions = torch.arange(x.size(0), device=x.device)
        x = self.position_dropout(
            x + self.position(positions).unsqueeze(1)
        )
        return self.encoder(x)


class Content_Cls(nn.Module):
    def __init__(
        self,
        d_model=CONTENT_FEATURE_DIM,
        nhead=8,
        num_encoder_layers=3,
        num_classes=3755,
        in_channels=3,
        backbone_name=CONTENT_BACKBONE_NAME,
        pretrained_backbone=False,
        **kwargs,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.feature_ext = Content_TR(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            in_channels=in_channels,
            backbone_name=backbone_name,
            pretrained_backbone=pretrained_backbone,
            **kwargs,
        )
        self.cls_head = nn.Linear(
            self.feature_ext.num_features, num_classes
        )
        self._reset_non_backbone_parameters()

    def _reset_non_backbone_parameters(self):
        modules = [
            self.feature_ext.encoder,
            self.feature_ext.position,
            self.cls_head,
        ]
        if isinstance(self.feature_ext.projection, nn.Linear):
            modules.append(self.feature_ext.projection)
        for module in modules:
            for parameter in module.parameters():
                if parameter.dim() > 1:
                    nn.init.xavier_uniform_(parameter)
        if self.cls_head.bias is not None:
            nn.init.zeros_(self.cls_head.bias)

    def encode(self, x):
        return self.feature_ext(x).mean(dim=0)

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
