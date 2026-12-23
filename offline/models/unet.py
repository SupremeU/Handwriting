import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint


def zero_module(module):
    for parameter in module.parameters():
        parameter.detach().zero_()
    return module


def timestep_embedding(timesteps, dim, max_period=10000, repeat_only=False):
    if repeat_only:
        return timesteps[:, None].repeat(1, dim)

    half = dim // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / half
    )
    angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat((angles.cos(), angles.sin()), dim=1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


def conv_nd(dims, *args, **kwargs):
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    if dims == 2:
        return nn.Conv2d(*args, **kwargs)
    if dims == 3:
        return nn.Conv3d(*args, **kwargs)
    raise ValueError(f"Unsupported dimensions: {dims}")


class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).to(x.dtype)


def normalization(channels):
    return GroupNorm32(32, channels)


def spatial_normalization(channels):
    return nn.GroupNorm(32, channels, eps=1e-6, affine=True)


class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        value, gate = self.proj(x).chunk(2, dim=-1)
        return value * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, glu=False, dropout=0.0):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = dim if dim_out is None else dim_out
        project_in = (
            GEGLU(dim, inner_dim)
            if glu
            else nn.Sequential(nn.Linear(dim, inner_dim), nn.GELU())
        )
        self.net = nn.Sequential(
            project_in,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out),
        )

    def forward(self, x):
        return self.net(x)


class CrossAttention(nn.Module):
    def __init__(
        self,
        query_dim,
        context_dim=None,
        heads=8,
        dim_head=64,
        dropout=0.0,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = query_dim if context_dim is None else context_dim
        self.scale = dim_head**-0.5
        self.heads = heads
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, context=None, mask=None):
        context = x if context is None else context
        query = self._split_heads(self.to_q(x))
        key = self._split_heads(self.to_k(context))
        value = self._split_heads(self.to_v(context))
        similarity = torch.einsum("bid,bjd->bij", query, key) * self.scale

        if mask is not None:
            batch_size = mask.shape[0]
            mask = mask[:, None, :].expand(batch_size, self.heads, -1)
            mask = mask.reshape(batch_size * self.heads, 1, -1)
            similarity.masked_fill_(~mask, -torch.finfo(similarity.dtype).max)

        attention = similarity.softmax(dim=-1)
        output = torch.einsum("bij,bjd->bid", attention, value)
        output = self._merge_heads(output)
        return self.to_out(output)

    def _split_heads(self, tensor):
        batch_size, length, width = tensor.shape
        head_dim = width // self.heads
        return (
            tensor.reshape(batch_size, length, self.heads, head_dim)
            .permute(0, 2, 1, 3)
            .reshape(batch_size * self.heads, length, head_dim)
            .contiguous()
        )

    def _merge_heads(self, tensor):
        batch_heads, length, head_dim = tensor.shape
        batch_size = batch_heads // self.heads
        return (
            tensor.reshape(batch_size, self.heads, length, head_dim)
            .permute(0, 2, 1, 3)
            .reshape(batch_size, length, self.heads * head_dim)
            .contiguous()
        )


class BasicTransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        n_heads,
        d_head,
        dropout=0.0,
        context_dim=None,
        gated_ff=True,
        checkpoint=True,
    ):
        super().__init__()
        self.attn1 = CrossAttention(
            query_dim=dim,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
        )
        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)
        self.attn2 = CrossAttention(
            query_dim=dim,
            context_dim=context_dim,
            heads=n_heads,
            dim_head=d_head,
            dropout=dropout,
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.checkpoint = checkpoint

    def forward(self, x, context=None, context_mask=None):
        if self.checkpoint and torch.is_grad_enabled():
            return torch_checkpoint(
                self._forward,
                x,
                context,
                context_mask,
                use_reentrant=False,
            )
        return self._forward(x, context, context_mask)

    def _forward(self, x, context=None, context_mask=None):
        x = self.attn1(self.norm1(x)) + x
        x = self.attn2(
            self.norm2(x), context=context, mask=context_mask
        ) + x
        return self.ff(self.norm3(x)) + x


class SpatialTransformer(nn.Module):
    def __init__(
        self,
        in_channels,
        n_heads,
        d_head,
        depth=1,
        dropout=0.1,
        context_dim=None,
        part="encoder",
        vocab_size=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        inner_dim = n_heads * d_head
        self.norm = spatial_normalization(in_channels)
        self.proj_in = nn.Conv2d(in_channels, inner_dim, kernel_size=1)
        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    inner_dim,
                    n_heads,
                    d_head,
                    dropout=dropout,
                    context_dim=context_dim,
                )
                for _ in range(depth)
            ]
        )
        self.proj_out = zero_module(
            nn.Conv2d(inner_dim, in_channels, kernel_size=1)
        )
        self.part = part

    def forward(self, x, context=None, context_mask=None):
        residual = x
        batch_size, _, height, width = x.shape
        x = self.proj_in(self.norm(x))
        if self.part != "sca":
            x = x.flatten(2).transpose(1, 2).contiguous()
        for block in self.transformer_blocks:
            x = block(
                x, context=context, context_mask=context_mask
            )
        if self.part != "sca":
            x = x.transpose(1, 2).reshape(
                batch_size, -1, height, width
            ).contiguous()
        return self.proj_out(x) + residual


class TimestepBlock(nn.Module):
    def forward(self, x, emb):
        raise NotImplementedError


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    def forward(self, x, emb, context=None, context_mask=None):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            elif isinstance(layer, SpatialTransformer):
                x = layer(x, context, context_mask)
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    def __init__(self, channels, use_conv, dims=2, out_channels=None, padding=1):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = nn.Conv2d(
                self.channels, self.out_channels, 3, padding=padding
            )

    def forward(self, x):
        if self.dims == 3:
            x = F.interpolate(
                x,
                (x.shape[2], x.shape[3] * 2, x.shape[4] * 2),
                mode="nearest",
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, channels, use_conv, dims=2, out_channels=None, padding=1):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = nn.Conv2d(
                self.channels,
                self.out_channels,
                3,
                stride=stride,
                padding=padding,
            )
        else:
            self.op = nn.AvgPool2d(kernel_size=stride, stride=stride)

    def forward(self, x):
        return self.op(x)


class ResBlock(TimestepBlock):
    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm
        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            nn.Conv2d(channels, self.out_channels, 3, padding=1),
        )
        self.updown = up or down

        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_channels,
                2 * self.out_channels
                if use_scale_shift_norm
                else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = nn.Conv2d(
                channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = nn.Conv2d(
                channels, self.out_channels, 1
            )

    def forward(self, x, emb):
        if self.use_checkpoint and torch.is_grad_enabled():
            return torch_checkpoint(
                self._forward, x, emb, use_reentrant=False
            )
        return self._forward(x, emb)

    def _forward(self, x, emb):
        if self.updown:
            h = self.in_layers[:-1](x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = self.in_layers[-1](h)
        else:
            h = self.in_layers(x)

        emb_out = self.emb_layers(emb).to(h.dtype)
        while emb_out.ndim < h.ndim:
            emb_out = emb_out[..., None]

        if self.use_scale_shift_norm:
            scale, shift = emb_out.chunk(2, dim=1)
            h = self.out_layers[0](h) * (1 + scale) + shift
            h = self.out_layers[1:](h)
        else:
            h = self.out_layers(h + emb_out)
        return self.skip_connection(x) + h


class AttentionBlock(nn.Module):
    def __init__(
        self,
        channels,
        num_heads=1,
        num_head_channels=-1,
        use_checkpoint=False,
        use_new_attention_order=False,
    ):
        super().__init__()
        self.channels = channels
        self.num_heads = (
            num_heads
            if num_head_channels == -1
            else channels // num_head_channels
        )
        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.attention = (
            QKVAttention(self.num_heads)
            if use_new_attention_order
            else QKVAttentionLegacy(self.num_heads)
        )
        self.proj_out = zero_module(nn.Conv2d(channels, channels, 1))

    def forward(self, x):
        if self.use_checkpoint and torch.is_grad_enabled():
            return torch_checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)

    def _forward(self, x):
        batch_size, channels, *spatial = x.shape
        x = x.reshape(batch_size, channels, -1)
        h = self.qkv(self.norm(x).unsqueeze(2)).squeeze(2)
        h = self.attention(h)
        h = self.proj_out(h.unsqueeze(2)).squeeze(2)
        return (x + h).reshape(batch_size, channels, *spatial)


def count_flops_attn(model, _x, output):
    batch_size, channels, *spatial = output[0].shape
    operations = 2 * batch_size * math.prod(spatial) ** 2 * channels
    model.total_ops += torch.DoubleTensor([operations])


class QKVAttentionLegacy(nn.Module):
    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        batch_size, width, length = qkv.shape
        head_channels = width // (3 * self.n_heads)
        query, key, value = qkv.reshape(
            batch_size * self.n_heads, head_channels * 3, length
        ).split(head_channels, dim=1)
        scale = 1 / math.sqrt(math.sqrt(head_channels))
        weight = torch.einsum(
            "bct,bcs->bts", query * scale, key * scale
        )
        weight = weight.float().softmax(dim=-1).to(weight.dtype)
        output = torch.einsum("bts,bcs->bct", weight, value)
        return output.reshape(batch_size, -1, length)

    @staticmethod
    def count_flops(model, _x, output):
        return count_flops_attn(model, _x, output)


class QKVAttention(nn.Module):
    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        batch_size, width, length = qkv.shape
        head_channels = width // (3 * self.n_heads)
        query, key, value = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(head_channels))
        weight = torch.einsum(
            "bct,bcs->bts",
            (query * scale).reshape(
                batch_size * self.n_heads, head_channels, length
            ),
            (key * scale).reshape(
                batch_size * self.n_heads, head_channels, length
            ),
        )
        weight = weight.float().softmax(dim=-1).to(weight.dtype)
        output = torch.einsum(
            "bts,bcs->bct",
            weight,
            value.reshape(batch_size * self.n_heads, head_channels, length),
        )
        return output.reshape(batch_size, -1, length)

    @staticmethod
    def count_flops(model, _x, output):
        return count_flops_attn(model, _x, output)


class UNetModel(nn.Module):
    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_ds,
        dropout=0.1,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        use_checkpoint=False,
        use_fp16=False,
        num_heads=-1,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        resblock_updown=False,
        use_new_attention_order=False,
        use_spatial_transformer=True,
        transformer_depth=1,
        context_dim=768,
        n_embed=None,
        legacy=False,
    ):
        super().__init__()
        if use_spatial_transformer and context_dim is None:
            raise ValueError("context_dim is required for spatial transformer")
        if context_dim is not None and not use_spatial_transformer:
            raise ValueError("context_dim requires spatial transformer")
        if num_heads == -1 and num_head_channels == -1:
            raise ValueError("num_heads or num_head_channels must be set")
        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_ds = attention_ds
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.use_checkpoint = use_checkpoint
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.predict_codebook_ids = n_embed is not None

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            nn.Linear(model_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )
        self._feature_size = model_channels
        input_block_channels = [model_channels]
        channels = model_channels
        downsample_rate = 1

        for level, multiplier in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        channels,
                        time_embed_dim,
                        dropout,
                        out_channels=multiplier * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                channels = multiplier * model_channels
                if downsample_rate in attention_ds:
                    heads, head_channels = self._attention_shape(
                        channels,
                        num_heads,
                        num_head_channels,
                        use_spatial_transformer,
                        legacy,
                    )
                    layers.append(
                        self._make_attention(
                            channels,
                            heads,
                            head_channels,
                            use_checkpoint,
                            use_new_attention_order,
                            use_spatial_transformer,
                            transformer_depth,
                            context_dim,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += channels
                input_block_channels.append(channels)

            if level != len(channel_mult) - 1:
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            channels,
                            time_embed_dim,
                            dropout,
                            out_channels=channels,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            channels,
                            conv_resample,
                            dims=dims,
                            out_channels=channels,
                        )
                    )
                )
                input_block_channels.append(channels)
                downsample_rate *= 2
                self._feature_size += channels

        heads, head_channels = self._attention_shape(
            channels,
            num_heads,
            num_head_channels,
            use_spatial_transformer,
            legacy,
        )
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                channels,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            self._make_attention(
                channels,
                heads,
                head_channels,
                use_checkpoint,
                use_new_attention_order,
                use_spatial_transformer,
                transformer_depth,
                context_dim,
            ),
            ResBlock(
                channels,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += channels

        self.output_blocks = nn.ModuleList()
        for level, multiplier in reversed(list(enumerate(channel_mult))):
            for block_index in range(num_res_blocks + 1):
                skip_channels = input_block_channels.pop()
                layers = [
                    ResBlock(
                        channels + skip_channels,
                        time_embed_dim,
                        dropout,
                        out_channels=model_channels * multiplier,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                channels = model_channels * multiplier
                if downsample_rate in attention_ds:
                    heads, head_channels = self._attention_shape(
                        channels,
                        num_heads,
                        num_head_channels,
                        use_spatial_transformer,
                        legacy,
                    )
                    attention = self._make_attention(
                        channels,
                        heads,
                        head_channels,
                        use_checkpoint,
                        use_new_attention_order,
                        use_spatial_transformer,
                        transformer_depth,
                        context_dim,
                        num_heads_upsample,
                    )
                    layers.append(attention)

                if level and block_index == num_res_blocks:
                    layers.append(
                        ResBlock(
                            channels,
                            time_embed_dim,
                            dropout,
                            out_channels=channels,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                        )
                        if resblock_updown
                        else Upsample(
                            channels,
                            conv_resample,
                            dims=dims,
                            out_channels=channels,
                        )
                    )
                    downsample_rate //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += channels

        self.out = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            zero_module(
                conv_nd(dims, model_channels, out_channels, 3, padding=1)
            ),
        )
        if self.predict_codebook_ids:
            self.id_predictor = nn.Sequential(
                normalization(channels),
                nn.Conv2d(model_channels, n_embed, 1),
                nn.LogSoftmax(dim=1),
            )

    @staticmethod
    def _attention_shape(
        channels,
        num_heads,
        num_head_channels,
        use_spatial_transformer,
        legacy,
    ):
        if num_head_channels == -1:
            heads = num_heads
            head_channels = channels // heads
        else:
            heads = channels // num_head_channels
            head_channels = num_head_channels
        if legacy:
            head_channels = (
                channels // heads
                if use_spatial_transformer
                else num_head_channels
            )
        return heads, head_channels

    @staticmethod
    def _make_attention(
        channels,
        heads,
        head_channels,
        use_checkpoint,
        use_new_attention_order,
        use_spatial_transformer,
        transformer_depth,
        context_dim,
        attention_heads=None,
    ):
        if use_spatial_transformer:
            return SpatialTransformer(
                channels,
                heads,
                head_channels,
                depth=transformer_depth,
                context_dim=context_dim,
            )
        return AttentionBlock(
            channels,
            use_checkpoint=use_checkpoint,
            num_heads=heads if attention_heads is None else attention_heads,
            num_head_channels=head_channels,
            use_new_attention_order=use_new_attention_order,
        )

    def forward(
        self,
        x,
        timesteps=None,
        Z=None,
        com_mean=None,
        context_mask=None,
    ):
        time = timestep_embedding(timesteps, self.model_channels)
        embedding = self.time_embed(time + com_mean)
        hidden = x.to(self.dtype)
        skip_connections = []

        for block in self.input_blocks:
            hidden = block(hidden, embedding, Z, context_mask)
            skip_connections.append(hidden)

        hidden = self.middle_block(hidden, embedding, Z, context_mask)
        for block in self.output_blocks:
            hidden = torch.cat([hidden, skip_connections.pop()], dim=1)
            hidden = block(hidden, embedding, Z, context_mask)

        hidden = hidden.to(x.dtype)
        if self.predict_codebook_ids:
            return self.id_predictor(hidden)
        return self.out(hidden)
