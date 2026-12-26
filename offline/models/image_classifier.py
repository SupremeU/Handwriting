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
        pretrained_backbone=False,
    ):
        super().__init__()
        if pretrained_backbone:
            weights = (
                models.ResNet18_Weights.DEFAULT
                if hasattr(models, "ResNet18_Weights")
                else "DEFAULT"
            )
        else:
            weights = None
        backbone = models.resnet18(weights=weights)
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
        self.feature_encoder = nn.Sequential(
            input_conv,
            *list(backbone.children())[1:-2],
        )
        self.projection = (
            nn.Identity() if d_model == 512 else nn.Linear(512, d_model)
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
        pretrained_backbone=False,
    ):
        super().__init__()
        self.feature_ext = Content_TR(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            in_channels=in_channels,
            pretrained_backbone=pretrained_backbone,
        )
        self.cls_head = nn.Linear(d_model, num_classes)
        self._reset_non_backbone_parameters()

    def _reset_non_backbone_parameters(self):
        for module in (
            self.feature_ext.encoder,
            self.feature_ext.position,
            self.cls_head,
        ):
            for parameter in module.parameters():
                if parameter.dim() > 1:
                    nn.init.xavier_uniform_(parameter)
        if self.cls_head.bias is not None:
            nn.init.zeros_(self.cls_head.bias)

    def forward(self, x):
        x = self.feature_ext(x)
        return self.cls_head(x.mean(dim=0))
