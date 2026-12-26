import torch
from torch import nn
from torchvision import models


class Content_TR(nn.Module):
    def __init__(
        self,
        d_model=512,
        nhead=8,
        num_encoder_layers=3,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=True,
        in_channels=3,
        backbone_name="resnet18",
        pretrained_backbone=False,
    ):
        super().__init__()
        backbone_builders = {
            "resnet18": (models.resnet18, 512),
            "resnet50": (models.resnet50, 2048),
        }
        if backbone_name not in backbone_builders:
            raise ValueError(
                f"Unsupported backbone {backbone_name!r}; "
                f"choose from {sorted(backbone_builders)}"
            )
        if pretrained_backbone:
            weight_enums = {
                "resnet18": getattr(models, "ResNet18_Weights", None),
                "resnet50": getattr(models, "ResNet50_Weights", None),
            }
            weight_enum = weight_enums[backbone_name]
            weights = weight_enum.DEFAULT if weight_enum is not None else "DEFAULT"
        else:
            weights = None
        backbone_builder, backbone_dim = backbone_builders[backbone_name]
        backbone = backbone_builder(weights=weights)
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
            if pretrained_backbone:
                if in_channels != 1:
                    raise ValueError(
                        "A pretrained ResNet18 input layer supports 1 or 3 channels"
                    )
                with torch.no_grad():
                    input_conv.weight.copy_(
                        backbone.conv1.weight.mean(dim=1, keepdim=True)
                    )
        backbone_layers = list(backbone.children())[1:-2]
        backbone_layers[2] = nn.Identity()
        self.feature_encoder = nn.Sequential(
            input_conv,
            *backbone_layers,
        )
        self.projection = (
            nn.Identity()
            if d_model == backbone_dim
            else nn.Linear(backbone_dim, d_model)
        )
        self.position = nn.Embedding(512, d_model)
        self.position_dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            norm_first=normalize_before,
            batch_first=False,
        )
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=encoder_norm,
            enable_nested_tensor=False,
        )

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
        d_model=512,
        nhead=8,
        num_encoder_layers=3,
        num_classes=3755,
        in_channels=3,
        backbone_name="resnet18",
        pretrained_backbone=False,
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
        )
        self.cls_head = nn.Linear(d_model, num_classes)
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
        x = self.feature_ext(x)
        return x.mean(dim=0)

    def forward_with_features(self, x):
        features = self.encode(x)
        return self.cls_head(features), features

    def forward(self, x):
        return self.cls_head(self.encode(x))
