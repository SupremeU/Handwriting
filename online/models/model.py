import torch
import torch.nn as nn

from models.gpt import GPT, GPTConfig
from models.ids_encoder import HierarchicalAggregator, IDSEncoder
from models.style_encoder import MultiScaleFormer


class SDT_Generator(nn.Module):
    """Style-disentangled trajectory generator for online handwriting."""

    def __init__(self):
        super().__init__()
        config = GPTConfig()
        self.GPT2 = GPT(config)
        self._reset_parameters()
        depths = [3, 3, 9, 3]
        embed_dims = [96, 192, 384, 512]
        num_heads = [3, 6, 10, 12]
        attention_heads = [1] * 3 + [3] * 3 + [7] * 5 + [9] * 4 + [11] * 3
        self.style_encoder = MultiScaleFormer(
            img_size=64,
            depths=depths,
            embed_dims=embed_dims,
            num_heads=num_heads,
            attention_heads=attention_heads,
            use_layer_scale=True,
            layer_scale_init_value=1e-6,
        )
        self.ids_encoder = IDSEncoder()
        self.hierarchical_aggregator = HierarchicalAggregator()
        self.start_token = nn.Parameter(torch.zeros(1, 1, 5))

    def _reset_parameters(self):
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(
        self,
        style_imgs,
        seq=None,
        writer_id=None,
        target_chars=None,
        style_chars=None,
        max_len=400,
        train=True,
    ):
        batch_size, num_imgs, in_planes, h, w = style_imgs.shape

        style_imgs_flat = style_imgs.reshape(-1, in_planes, h, w)
        style_embe = self.style_encoder(style_imgs_flat).reshape(
            batch_size, num_imgs, 4, 512
        )
        if train:
            anc, pos, neg = construct_triplets(style_embe.mean(2), writer_id)

        (
            com_embed,
            stroke_embed,
            radical_embed,
            len_com,
            len_stroke,
            len_radical,
        ) = self.ids_encoder(target_chars)

        half = num_imgs // 2 if train and num_imgs > 5 else num_imgs
        style_chars_ref = [chars[:half] for chars in style_chars]
        ref_stroke, ref_len_stroke = self.ids_encoder(
            style_chars_ref, modes=("stroke",)
        )

        sim = self.ids_encoder.compute_similarity(
            stroke_embed, len_stroke, ref_stroke, ref_len_stroke
        )

        Z, context_mask = self.hierarchical_aggregator(
            style_embe[:, :half],
            com_embed,
            radical_embed,
            sim,
            len_com,
            len_radical,
        )
        component_mask = self.hierarchical_aggregator.length_mask(
            len_com, com_embed.shape[1]
        )

        if not train:
            start_token = self.start_token.expand(batch_size, -1, -1)
            seq_emb = self.GPT2.SeqtoEmb(start_token)
            return self.GPT2.generate(
                idx=seq_emb,
                x_style=Z,
                embeddings=com_embed,
                max_new_tokens=max_len,
                style_mask=context_mask,
                embedding_mask=component_mask,
            )

        start_token_expanded = self.start_token.expand(batch_size, -1, -1)
        seq = torch.cat([start_token_expanded, seq], dim=1)

        seq_emb = self.GPT2.SeqtoEmb(seq)
        logits = self.GPT2(
            seq_emb,
            Z,
            com_embed,
            style_mask=context_mask,
            embedding_mask=component_mask,
        )
        logits = logits[:, com_embed.shape[1]:]

        return self.GPT2.EmbtoSeq(logits), anc, pos, neg


def construct_triplets(style_embeds, writer_ids):
    batch_size, num_samples, channels = style_embeds.shape
    half = num_samples // 2
    different_writer = writer_ids[:, None] != writer_ids[None, :]
    valid_rows = different_writer.any(dim=1)

    if not valid_rows.any():
        empty = style_embeds.new_empty((0, channels))
        return empty, empty, empty

    scores = torch.rand(
        batch_size, batch_size, device=style_embeds.device
    ).masked_fill(~different_writer, -1)
    negative_writer = scores.argmax(dim=1)

    anchor = style_embeds[valid_rows, :half].reshape(-1, channels)
    positive = style_embeds[valid_rows, half : 2 * half].reshape(-1, channels)
    negative = style_embeds[negative_writer[valid_rows], :half].reshape(
        -1, channels
    )
    return anchor, positive, negative
