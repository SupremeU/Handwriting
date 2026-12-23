import math

import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

from models.layout_encoder import InstanceLayoutEncoder


def zero_module(module):
    for parameter in module.parameters():
        parameter.detach().zero_()
    return module


def normalization(channels):
    return nn.GroupNorm(32, channels)


def timestep_embedding(timesteps, dim, max_period=10000):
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


class FeedForward(nn.Module):
    def __init__(self, channels, dropout):
        super().__init__()
        self.projection = nn.Linear(channels, channels * 8)
        self.output = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(channels * 4, channels),
        )

    def forward(self, x):
        value, gate = self.projection(x).chunk(2, dim=-1)
        return self.output(value * F.gelu(gate))


class AdaLayerNormZero(nn.Module):
    def __init__(self, channels, time_channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels, elementwise_affine=False)
        self.modulation = nn.Sequential(
            nn.SiLU(),
            zero_module(nn.Linear(time_channels, channels * 6)),
        )

    def forward(self, x, time_embedding):
        shift, scale, gate, ff_shift, ff_scale, ff_gate = self.modulation(
            time_embedding
        ).chunk(6, dim=-1)
        normalized = self.norm(x) * (1 + scale[:, None]) + shift[:, None]
        return normalized, gate, ff_shift, ff_scale, ff_gate


class JointAttention(nn.Module):
    def __init__(self, channels, num_heads, dropout):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.image_qkv = nn.Linear(channels, channels * 3)
        self.context_qkv = nn.Linear(channels, channels * 3)
        self.image_output = nn.Linear(channels, channels)
        self.context_output = nn.Linear(channels, channels)
        self.dropout = dropout

    def _split_heads(self, tokens):
        batch_size = tokens.shape[0]
        return tokens.view(
            batch_size, -1, self.num_heads, self.head_dim
        ).transpose(1, 2)

    def forward(self, image_tokens, context_tokens, context_mask=None):
        image_q, image_k, image_v = self.image_qkv(image_tokens).chunk(3, dim=-1)
        context_q, context_k, context_v = self.context_qkv(context_tokens).chunk(
            3, dim=-1
        )
        query = torch.cat((image_q, context_q), dim=1)
        key = torch.cat((image_k, context_k), dim=1)
        value = torch.cat((image_v, context_v), dim=1)

        attention_mask = None
        if context_mask is not None:
            image_mask = torch.ones(
                image_tokens.shape[:2], device=image_tokens.device, dtype=torch.bool
            )
            attention_mask = torch.cat((image_mask, context_mask), dim=1)
            attention_mask = attention_mask[:, None, None]

        attended = F.scaled_dot_product_attention(
            self._split_heads(query),
            self._split_heads(key),
            self._split_heads(value),
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(
            query.shape[0], query.shape[1], self.channels
        )
        image_length = image_tokens.shape[1]
        return (
            self.image_output(attended[:, :image_length]),
            self.context_output(attended[:, image_length:]),
        )


class InstanceAssembleAttention(nn.Module):
    """Cascaded global and instance attention from InstanceAssemble."""

    def __init__(
        self,
        channels,
        encoder_channels,
        time_channels,
        num_heads,
        dropout,
    ):
        super().__init__()
        self.channels = channels
        self.layout_projection = nn.Linear(encoder_channels, channels)
        self.image_norm = AdaLayerNormZero(channels, time_channels)
        self.context_norm = AdaLayerNormZero(channels, time_channels)
        self.image_ff_norm = nn.LayerNorm(channels, elementwise_affine=False)
        self.context_ff_norm = nn.LayerNorm(channels, elementwise_affine=False)
        self.image_feed_forward = FeedForward(channels, dropout)
        self.context_feed_forward = FeedForward(channels, dropout)
        self.attention = JointAttention(channels, num_heads, dropout)
        self.instance_output = zero_module(nn.Linear(channels, channels))
        self.layout_output = nn.Linear(channels, encoder_channels)
        # Disabled on the final attention layer, whose updated layout tokens
        # have no downstream consumer (avoids unused parameters under DDP).
        self.update_layout = True

    @staticmethod
    def _box_indices(box, height, width):
        x1, y1, x2, y2 = box.float().clamp(0, 1)
        left = torch.floor(torch.minimum(x1, x2) * width).long().clamp(0, width - 1)
        top = torch.floor(torch.minimum(y1, y2) * height).long().clamp(0, height - 1)
        right = torch.ceil(torch.maximum(x1, x2) * width).long().clamp(1, width)
        bottom = torch.ceil(torch.maximum(y1, y2) * height).long().clamp(1, height)
        right = torch.maximum(right, left + 1)
        bottom = torch.maximum(bottom, top + 1)

        rows = torch.arange(top, bottom, device=box.device)
        columns = torch.arange(left, right, device=box.device)
        return (rows[:, None] * width + columns[None, :]).flatten()

    @staticmethod
    def _apply_feed_forward(x, norm, feed_forward, shift, scale, gate):
        normalized = norm(x) * (1 + scale[:, None]) + shift[:, None]
        return x + gate[:, None] * feed_forward(normalized)

    def forward(
        self,
        x,
        time_embedding,
        layout_hidden_states,
        layout_masks,
        layout_boxes,
    ):
        batch_size, channels, height, width = x.shape
        image_tokens = x.flatten(2).transpose(1, 2)
        initial_layout_tokens = self.layout_projection(layout_hidden_states)
        layout_tokens = initial_layout_tokens

        (
            normalized_image,
            image_gate,
            image_ff_shift,
            image_ff_scale,
            image_ff_gate,
        ) = self.image_norm(image_tokens, time_embedding)
        (
            normalized_layout,
            layout_gate,
            layout_ff_shift,
            layout_ff_scale,
            layout_ff_gate,
        ) = self.context_norm(layout_tokens, time_embedding)
        image_update, layout_update = self.attention(
            normalized_image, normalized_layout, layout_masks
        )
        image_tokens = image_tokens + image_gate[:, None] * image_update
        layout_tokens = (
            layout_tokens + layout_gate[:, None] * layout_update
        ) * layout_masks.unsqueeze(-1)
        image_tokens = self._apply_feed_forward(
            image_tokens,
            self.image_ff_norm,
            self.image_feed_forward,
            image_ff_shift,
            image_ff_scale,
            image_ff_gate,
        )
        layout_tokens = self._apply_feed_forward(
            layout_tokens,
            self.context_ff_norm,
            self.context_feed_forward,
            layout_ff_shift,
            layout_ff_scale,
            layout_ff_gate,
        ) * layout_masks.unsqueeze(-1)

        valid_objects = layout_masks.nonzero()
        (
            normalized_image,
            image_gate,
            image_ff_shift,
            image_ff_scale,
            image_ff_gate,
        ) = self.image_norm(image_tokens, time_embedding)
        (
            normalized_layout,
            layout_gate,
            layout_ff_shift,
            layout_ff_scale,
            layout_ff_gate,
        ) = self.context_norm(layout_tokens, time_embedding)

        regions = []
        image_updates = []
        layout_updates = []
        for batch_index, object_index in valid_objects:
            indices = self._box_indices(
                layout_boxes[batch_index, object_index], height, width
            )
            regions.append((batch_index, indices))
            image_update, layout_update = self.attention(
                normalized_image[batch_index, indices][None],
                normalized_layout[batch_index, object_index][None, None],
            )
            image_updates.append(self.instance_output(image_update.squeeze(0)))
            if self.update_layout:
                layout_updates.append(layout_update.squeeze(0).squeeze(0))

        additions = x.new_zeros(batch_size, height * width, channels)
        counts = x.new_zeros(batch_size, height * width, 1)
        for region_index, (batch_index, indices) in enumerate(regions):
            flat_indices = batch_index * height * width + indices
            additions.view(-1, channels).index_add_(
                0, flat_indices, image_updates[region_index]
            )
            counts.view(-1, 1).index_add_(
                0, flat_indices, x.new_ones(indices.numel(), 1)
            )

        image_tokens = image_tokens + image_gate[:, None] * (
            additions / counts.clamp_min(1)
        )
        if self.update_layout:
            layout_additions = layout_tokens.new_zeros(layout_tokens.shape)
            layout_additions[valid_objects[:, 0], valid_objects[:, 1]] = (
                torch.stack(layout_updates)
            )
            layout_tokens = (
                layout_tokens + layout_gate[:, None] * layout_additions
            ) * layout_masks.unsqueeze(-1)
        image_tokens = self._apply_feed_forward(
            image_tokens,
            self.image_ff_norm,
            self.image_feed_forward,
            image_ff_shift,
            image_ff_scale,
            image_ff_gate,
        )
        if self.update_layout:
            layout_tokens = self._apply_feed_forward(
                layout_tokens,
                self.context_ff_norm,
                self.context_feed_forward,
                layout_ff_shift,
                layout_ff_scale,
                layout_ff_gate,
            ) * layout_masks.unsqueeze(-1)
            next_layout = layout_hidden_states + self.layout_output(
                layout_tokens - initial_layout_tokens
            ) * layout_masks.unsqueeze(-1)
        else:
            next_layout = layout_hidden_states
        return (
            image_tokens.transpose(1, 2).reshape(
                batch_size, channels, height, width
            ),
            next_layout,
        )


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_channels, dropout):
        super().__init__()
        self.input = nn.Sequential(
            normalization(in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
        )
        self.time = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_channels, out_channels),
        )
        self.output = nn.Sequential(
            normalization(out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            zero_module(nn.Conv2d(out_channels, out_channels, 3, padding=1)),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x, time_embedding):
        hidden = self.input(x)
        hidden = hidden + self.time(time_embedding)[:, :, None, None]
        return self.skip(x) + self.output(hidden)


class ConditionedSequential(nn.Sequential):
    def forward(
        self,
        x,
        time_embedding,
        layout_hidden_states,
        layout_masks,
        layout_boxes,
    ):
        for layer in self:
            if isinstance(layer, ResBlock):
                x = layer(x, time_embedding)
            elif isinstance(layer, InstanceAssembleAttention):
                x, layout_hidden_states = layer(
                    x,
                    time_embedding,
                    layout_hidden_states,
                    layout_masks,
                    layout_boxes,
                )
            else:
                x = layer(x)
        return x, layout_hidden_states


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNetModel(nn.Module):
    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_ds,
        channel_mult,
        num_heads,
        num_classes,
        encoder_channels=128,
        dropout=0.1,
        gradient_checkpointing=False,
    ):
        super().__init__()
        time_channels = model_channels * 4
        self.model_channels = model_channels
        self.gradient_checkpointing = gradient_checkpointing
        self.time_embedding = nn.Sequential(
            nn.Linear(model_channels, time_channels),
            nn.SiLU(),
            nn.Linear(time_channels, time_channels),
        )
        self.layout_encoder = InstanceLayoutEncoder(num_classes, encoder_channels)

        self.input_blocks = nn.ModuleList(
            [ConditionedSequential(nn.Conv2d(in_channels, model_channels, 3, padding=1))]
        )
        skip_channels = [model_channels]
        channels = model_channels
        downsample = 1
        for level, multiplier in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                next_channels = multiplier * model_channels
                layers = [ResBlock(channels, next_channels, time_channels, dropout)]
                channels = next_channels
                if downsample in attention_ds:
                    layers.append(
                        InstanceAssembleAttention(
                            channels,
                            encoder_channels,
                            time_channels,
                            num_heads,
                            dropout,
                        )
                    )
                self.input_blocks.append(ConditionedSequential(*layers))
                skip_channels.append(channels)

            if level != len(channel_mult) - 1:
                self.input_blocks.append(ConditionedSequential(Downsample(channels)))
                skip_channels.append(channels)
                downsample *= 2

        self.middle_block = ConditionedSequential(
            ResBlock(channels, channels, time_channels, dropout),
            InstanceAssembleAttention(
                channels,
                encoder_channels,
                time_channels,
                num_heads,
                dropout,
            ),
            ResBlock(channels, channels, time_channels, dropout),
        )

        self.output_blocks = nn.ModuleList()
        for level, multiplier in reversed(list(enumerate(channel_mult))):
            for block_index in range(num_res_blocks + 1):
                layers = [
                    ResBlock(
                        channels + skip_channels.pop(),
                        model_channels * multiplier,
                        time_channels,
                        dropout,
                    )
                ]
                channels = model_channels * multiplier
                if downsample in attention_ds:
                    layers.append(
                        InstanceAssembleAttention(
                            channels,
                            encoder_channels,
                            time_channels,
                            num_heads,
                            dropout,
                        )
                    )
                if level and block_index == num_res_blocks:
                    layers.append(Upsample(channels))
                    downsample //= 2
                self.output_blocks.append(ConditionedSequential(*layers))

        # The last attention block's layout update is never consumed by the
        # output convolution, so drop its layout_output projection. Otherwise
        # those parameters receive no gradient and DDP rejects the model.
        last_attention = None
        for block in self.output_blocks:
            for layer in block:
                if isinstance(layer, InstanceAssembleAttention):
                    last_attention = layer
        if last_attention is not None:
            last_attention.update_layout = False
            del last_attention.layout_output

        self.output = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            zero_module(nn.Conv2d(channels, out_channels, 3, padding=1)),
        )

    def _run_block(
        self,
        block,
        hidden,
        time_embedding,
        layout_hidden_states,
        layout_masks,
        layout_boxes,
    ):
        if self.gradient_checkpointing and self.training:
            return checkpoint.checkpoint(
                block,
                hidden,
                time_embedding,
                layout_hidden_states,
                layout_masks,
                layout_boxes,
                use_reentrant=False,
            )
        return block(
            hidden,
            time_embedding,
            layout_hidden_states,
            layout_masks,
            layout_boxes,
        )

    def forward(self, x, timesteps, obj_bbox, obj_class, is_valid_obj):
        layout = self.layout_encoder(
            obj_class=obj_class,
            obj_bbox=obj_bbox,
            is_valid_obj=is_valid_obj,
        )
        time_embedding = self.time_embedding(
            timestep_embedding(timesteps, self.model_channels)
        )
        layout_hidden_states = layout["layout_hidden_states"]
        layout_masks = layout["layout_masks"]
        layout_boxes = layout["layout_boxes"]

        hidden = x
        skips = []
        for block in self.input_blocks:
            hidden, layout_hidden_states = self._run_block(
                block,
                hidden,
                time_embedding,
                layout_hidden_states,
                layout_masks,
                layout_boxes,
            )
            skips.append(hidden)
        hidden, layout_hidden_states = self._run_block(
            self.middle_block,
            hidden,
            time_embedding,
            layout_hidden_states,
            layout_masks,
            layout_boxes,
        )
        for block in self.output_blocks:
            hidden, layout_hidden_states = self._run_block(
                block,
                torch.cat((hidden, skips.pop()), dim=1),
                time_embedding,
                layout_hidden_states,
                layout_masks,
                layout_boxes,
            )
        return self.output(hidden)
