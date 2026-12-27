"""LITv2-S backbone adapted for 64x64 handwriting classification.

This file is derived from the official LITv2 implementation:
https://github.com/ziplab/LITv2

Copyright (c) 2022 Zhuang Intelligent Processing Lab.
Licensed under the Apache License, Version 2.0.

Changes from the official implementation:
- use torchvision's maintained deformable convolution operator;
- expose a small factory and official ImageNet checkpoint loader;
- support adapting the RGB patch embedding to grayscale input.
"""

import math

import torch
import torch.nn as nn
from torchvision.ops import deform_conv2d


LITV2_S_WEIGHTS_URL = (
    "https://github.com/ziplab/LITv2/releases/download/v1.0/litv2_s.pth"
)


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape, dtype=x.dtype, device=x.device
        )
        random_tensor.floor_()
        return x * random_tensor / keep_prob


class DeformConv2dPack(nn.Module):
    """Torchvision equivalent of the DCN pack used by official LITv2."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation=1,
        groups=1,
        deformable_groups=1,
        bias=True,
    ):
        super().__init__()
        kernel_size = (kernel_size, kernel_size)
        self.stride = (stride, stride)
        self.padding = (padding, padding)
        self.dilation = (dilation, dilation)
        self.groups = groups
        self.deformable_groups = deformable_groups
        self.weight = nn.Parameter(
            torch.empty(
                out_channels,
                in_channels // groups,
                kernel_size[0],
                kernel_size[1],
            )
        )
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        offset_channels = (
            deformable_groups * 2 * kernel_size[0] * kernel_size[1]
        )
        self.conv_offset = nn.Conv2d(
            in_channels,
            offset_channels,
            kernel_size=kernel_size,
            stride=self.stride,
            padding=self.padding,
            bias=True,
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
        nn.init.zeros_(self.conv_offset.weight)
        nn.init.zeros_(self.conv_offset.bias)

    def forward(self, x):
        output_dtype = x.dtype
        # Torchvision DCN does not support bfloat16 on every backend. Keep
        # this small downsampling operation in fp32 while the surrounding
        # LITv2 blocks continue to benefit from autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            offset = self.conv_offset(x)
            output = deform_conv2d(
                x,
                offset,
                self.weight,
                self.bias,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
            )
        return output.to(output_dtype)


class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=4,
        in_chans=3,
        embed_dim=96,
        norm_layer=None,
    ):
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.patches_resolution = [
            self.img_size[0] // self.patch_size[0],
            self.img_size[1] // self.patch_size[1],
        ]
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.norm = norm_layer(embed_dim) if norm_layer else None

    def forward(self, x):
        _, _, height, width = x.shape
        if (height, width) != self.img_size:
            raise ValueError(
                f"Expected input size {self.img_size}, got {(height, width)}"
            )
        x = self.proj(x).flatten(2).transpose(1, 2)
        return self.norm(x) if self.norm is not None else x


class DTM(nn.Module):
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.dconv = DeformConv2dPack(
            dim, dim * 2, kernel_size=2, stride=2, padding=0
        )
        self.norm_layer = nn.BatchNorm2d(dim * 2)
        self.act_layer = nn.GELU()

    def forward(self, x):
        height, width = self.input_resolution
        batch, length, channels = x.shape
        if length != height * width:
            raise ValueError("Input feature has the wrong token count")
        x = x.reshape(batch, height, width, channels)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act_layer(self.norm_layer(self.dconv(x)))
        return x.flatten(2).transpose(1, 2)


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size=3, stride=1, padding=1, groups=dim
        )

    def forward(self, x):
        batch, length, channels = x.shape
        side = math.isqrt(length)
        if side * side != length:
            raise ValueError("LITv2 expects a square token grid")
        x = x.transpose(1, 2).reshape(batch, channels, side, side)
        return self.dwconv(x).flatten(2).transpose(1, 2)


class DWMlp(nn.Module):
    def __init__(self, in_features, hidden_features, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)
        convolution = self.dwconv.dwconv
        fan_out = (
            convolution.kernel_size[0]
            * convolution.kernel_size[1]
            * convolution.out_channels
            // convolution.groups
        )
        nn.init.normal_(convolution.weight, 0, math.sqrt(2.0 / fan_out))
        if convolution.bias is not None:
            nn.init.zeros_(convolution.bias)

    def forward(self, x):
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


class HiLo(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        qkv_bias=True,
        qk_scale=None,
        window_size=2,
        alpha=0.9,
    ):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        head_dim = dim // num_heads
        self.dim = dim
        self.l_heads = int(num_heads * alpha)
        self.l_dim = self.l_heads * head_dim
        self.h_heads = num_heads - self.l_heads
        self.h_dim = self.h_heads * head_dim
        self.ws = window_size
        if self.ws == 1:
            self.h_heads = 0
            self.h_dim = 0
            self.l_heads = num_heads
            self.l_dim = dim
        self.scale = qk_scale or head_dim**-0.5

        if self.l_heads:
            if self.ws != 1:
                self.sr = nn.AvgPool2d(self.ws, stride=self.ws)
            self.l_q = nn.Linear(dim, self.l_dim, bias=qkv_bias)
            self.l_kv = nn.Linear(dim, self.l_dim * 2, bias=qkv_bias)
            self.l_proj = nn.Linear(self.l_dim, self.l_dim)
        if self.h_heads:
            self.h_qkv = nn.Linear(dim, self.h_dim * 3, bias=qkv_bias)
            self.h_proj = nn.Linear(self.h_dim, self.h_dim)

    def hifi(self, x):
        batch, height, width, _ = x.shape
        if height % self.ws or width % self.ws:
            raise ValueError("Feature size must be divisible by window size")
        h_groups = height // self.ws
        w_groups = width // self.ws
        total_groups = h_groups * w_groups
        x = x.reshape(
            batch, h_groups, self.ws, w_groups, self.ws, self.dim
        ).transpose(2, 3)
        qkv = self.h_qkv(x).reshape(
            batch,
            total_groups,
            -1,
            3,
            self.h_heads,
            self.h_dim // self.h_heads,
        )
        q, k, v = qkv.permute(3, 0, 1, 4, 2, 5).unbind(0)
        attention = (q @ k.transpose(-2, -1)) * self.scale
        attention = attention.softmax(dim=-1)
        x = (attention @ v).transpose(2, 3).reshape(
            batch, h_groups, w_groups, self.ws, self.ws, self.h_dim
        )
        x = x.transpose(2, 3).reshape(
            batch, height, width, self.h_dim
        )
        return self.h_proj(x)

    def lofi(self, x):
        batch, height, width, channels = x.shape
        q = self.l_q(x).reshape(
            batch,
            height * width,
            self.l_heads,
            self.l_dim // self.l_heads,
        ).permute(0, 2, 1, 3)
        if self.ws > 1:
            pooled = self.sr(x.permute(0, 3, 1, 2))
            pooled = pooled.reshape(batch, channels, -1).permute(0, 2, 1)
        else:
            pooled = x.reshape(batch, -1, channels)
        kv = self.l_kv(pooled).reshape(
            batch,
            -1,
            2,
            self.l_heads,
            self.l_dim // self.l_heads,
        ).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        attention = (q @ k.transpose(-2, -1)) * self.scale
        attention = attention.softmax(dim=-1)
        x = (attention @ v).transpose(1, 2)
        x = x.reshape(batch, height, width, self.l_dim)
        return self.l_proj(x)

    def forward(self, x):
        batch, length, channels = x.shape
        side = math.isqrt(length)
        if side * side != length:
            raise ValueError("LITv2 expects a square token grid")
        x = x.reshape(batch, side, side, channels)
        if not self.h_heads:
            return self.lofi(x).reshape(batch, length, channels)
        if not self.l_heads:
            return self.hifi(x).reshape(batch, length, channels)
        x = torch.cat((self.hifi(x), self.lofi(x)), dim=-1)
        return x.reshape(batch, length, channels)


class ConvFFNBlock(nn.Module):
    def __init__(self, dim, drop_path=0.0, drop=0.0, **_):
        super().__init__()
        self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = DWMlp(dim, dim * 4, drop=drop)

    def forward(self, x):
        return x + self.drop_path(self.mlp(self.norm2(x)))


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        drop_path=0.0,
        drop=0.0,
        qkv_bias=True,
        qk_scale=None,
        local_ws=2,
        alpha=0.9,
        **_,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = HiLo(
            dim,
            num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            window_size=local_ws,
            alpha=alpha,
        )
        self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = DWMlp(dim, dim * 4, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class LITLayer(nn.Module):
    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        drop=0.0,
        drop_path=0.0,
        qkv_bias=True,
        qk_scale=None,
        downsample=None,
        has_msa=True,
        local_ws=2,
        alpha=0.9,
    ):
        super().__init__()
        block_type = Block if has_msa else ConvFFNBlock
        self.blocks = nn.ModuleList(
            [
                block_type(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    drop_path=(
                        drop_path[index]
                        if isinstance(drop_path, list)
                        else drop_path
                    ),
                    local_ws=local_ws,
                    alpha=alpha,
                )
                for index in range(depth)
            ]
        )
        self.downsample = (
            downsample(input_resolution, dim=dim)
            if downsample is not None
            else None
        )

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.downsample(x) if self.downsample is not None else x


class LITv2(nn.Module):
    def __init__(
        self,
        img_size=64,
        in_chans=3,
        num_classes=0,
        embed_dim=96,
        depths=(2, 2, 6, 2),
        num_heads=(3, 6, 12, 24),
        drop_rate=0.0,
        drop_path_rate=0.2,
        qkv_bias=True,
        qk_scale=None,
        has_msa=(0, 0, 1, 1),
        alpha=0.9,
        local_ws=(0, 0, 2, 1),
    ):
        super().__init__()
        self.num_features = embed_dim * 2 ** (len(depths) - 1)
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=4,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=nn.LayerNorm,
        )
        resolution = self.patch_embed.patches_resolution
        path_rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.layers = nn.ModuleList()
        for stage in range(len(depths)):
            start = sum(depths[:stage])
            self.layers.append(
                LITLayer(
                    dim=embed_dim * 2**stage,
                    input_resolution=(
                        resolution[0] // 2**stage,
                        resolution[1] // 2**stage,
                    ),
                    depth=depths[stage],
                    num_heads=num_heads[stage],
                    drop=drop_rate,
                    drop_path=path_rates[start : start + depths[stage]],
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    downsample=DTM if stage < len(depths) - 1 else None,
                    has_msa=bool(has_msa[stage]),
                    local_ws=local_ws[stage],
                    alpha=alpha,
                )
            )
        self.norm = nn.LayerNorm(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = (
            nn.Linear(self.num_features, num_classes)
            if num_classes > 0
            else nn.Identity()
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward_features(self, x):
        x = self.patch_embed(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.avgpool(x.transpose(1, 2)).flatten(1)

    def forward(self, x):
        return self.head(self.forward_features(x))


def litv2_small(img_size=64, in_channels=3, pretrained=False):
    model = LITv2(img_size=img_size, in_chans=in_channels, num_classes=0)
    if pretrained:
        print(
            "Loading ImageNet-pretrained LITv2-S backbone...", flush=True
        )
        checkpoint = torch.hub.load_state_dict_from_url(
            LITV2_S_WEIGHTS_URL,
            map_location="cpu",
            progress=True,
        )
        state = checkpoint.get("model", checkpoint)
        state = dict(state)
        state.pop("head.weight", None)
        state.pop("head.bias", None)
        patch_weight = state["patch_embed.proj.weight"]
        if in_channels == 1:
            state["patch_embed.proj.weight"] = patch_weight.mean(
                dim=1, keepdim=True
            )
        elif in_channels != 3:
            raise ValueError(
                "Pretrained LITv2-S supports one or three input channels"
            )
        model.load_state_dict(state, strict=True)
        print("Loaded ImageNet-pretrained LITv2-S backbone.", flush=True)
    return model


def litv2_optimizer_groups(
    model, base_lr, weight_decay=1e-4, offset_lr_scale=0.01
):
    """Match the official LITv2 AdamW parameter grouping."""
    decay = []
    no_decay = []
    offset = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim == 1 or name.endswith(".bias"):
            no_decay.append(parameter)
        elif "conv_offset" in name:
            offset.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
        {
            "params": offset,
            "lr": base_lr * offset_lr_scale,
            "weight_decay": weight_decay,
        },
    ]
