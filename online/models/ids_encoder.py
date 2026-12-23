import itertools
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from parse_config import cfg


IDC = ("⿰", "⿱", "⿲", "⿳", "⿴", "⿵", "⿶", "⿷", "⿸", "⿹", "⿺", "⿻")
MODES = ("component", "stroke", "radical")
MAX_LENGTHS = {"component": 30, "stroke": 60, "radical": 15}


def load_maps_and_vocabs():
    data_dir = Path(cfg.data_loader.data_dir)
    maps = {}
    vocabs = {}
    for mode in MODES:
        with (data_dir / f"{mode}_map.json").open(encoding="utf-8") as file:
            mapping = json.load(file)
        maps[mode] = mapping
        symbols = sorted(
            {
                symbol
                for sequence in mapping.values()
                for symbol in sequence
                if symbol not in IDC
            }
        )
        vocabs[mode] = {
            token: index
            for index, token in enumerate(
                itertools.chain(["pad"], IDC, symbols)
            )
        }
    return maps, vocabs


class IDSEncoder(nn.Module):
    def __init__(self, n_embd=512):
        super().__init__()
        self.embeddings = nn.ModuleDict()
        maps, vocabs = load_maps_and_vocabs()

        for mode, vocab in vocabs.items():
            self.embeddings[mode] = nn.Embedding(len(vocab), n_embd)

        characters = sorted(
            set().union(*(mapping.keys() for mapping in maps.values()))
        )
        self.pad_char_index = 0
        self.unknown_char_index = 1
        self.char_to_index = {
            character: index + 2 for index, character in enumerate(characters)
        }

        table_size = len(characters) + 2
        for mode in MODES:
            max_length = MAX_LENGTHS[mode]
            vocab = vocabs[mode]
            tokens = torch.full(
                (table_size, max_length), vocab["pad"], dtype=torch.long
            )
            lengths = torch.zeros(table_size, dtype=torch.long)
            for character, index in self.char_to_index.items():
                sequence = maps[mode].get(character, [])[:max_length]
                lengths[index] = len(sequence)
                for position, symbol in enumerate(sequence):
                    tokens[index, position] = vocab.get(symbol, vocab["pad"])
            self.register_buffer(f"{mode}_tokens", tokens, persistent=False)
            self.register_buffer(f"{mode}_lengths", lengths, persistent=False)

    @staticmethod
    def compute_similarity(target, target_lengths, references, reference_lengths):
        target = F.normalize(target, p=2, dim=-1)
        references = F.normalize(references, p=2, dim=-1)

        target_mask = (
            torch.arange(target.shape[1], device=target.device)[None, :]
            < target_lengths[:, None]
        )
        reference_mask = (
            torch.arange(references.shape[2], device=references.device)[None, None, :]
            < reference_lengths[:, :, None]
        )

        target_mean = torch.einsum(
            "bnc,bn->bc", target, target_mask.to(target.dtype)
        ) / target_lengths.clamp(min=1).unsqueeze(-1)
        reference_mean = torch.einsum(
            "bkmc,bkm->bkc",
            references,
            reference_mask.to(references.dtype),
        ) / reference_lengths.clamp(min=1).unsqueeze(-1)

        scores = torch.einsum("bkc,bc->bk", reference_mean, target_mean)
        return F.softmax(scores, dim=1)

    def _sequence_indices(self, sequence):
        nested = isinstance(sequence[0], (list, tuple))
        shape = (len(sequence), len(sequence[0])) if nested else (len(sequence),)
        characters = (
            [character for row in sequence for character in row]
            if nested
            else sequence
        )
        return torch.tensor(
            [
                self.pad_char_index
                if character == "[PAD]"
                else self.char_to_index.get(character, self.unknown_char_index)
                for character in characters
            ],
            dtype=torch.long,
            device=self.embeddings["component"].weight.device,
        ).view(shape)

    def forward(self, sequence, modes=MODES):
        indices = self._sequence_indices(sequence)
        pad_mask = indices == self.pad_char_index
        embeddings = []
        lengths = []

        for mode in modes:
            tokens = getattr(self, f"{mode}_tokens")[indices]
            embeddings.append(
                self.embeddings[mode](tokens).masked_fill(
                    pad_mask[..., None, None], 0
                )
            )
            lengths.append(getattr(self, f"{mode}_lengths")[indices])

        return (*embeddings, *lengths)


class HierarchicalAggregator(nn.Module):
    def __init__(self, c_out=512, dropout_p=0.0):
        super().__init__()
        self.c_out = c_out
        self.n_head = 8
        self.dropout_p = dropout_p

        self.q_linear_c = nn.Linear(c_out, c_out, bias=False)
        self.kv_linear_c = nn.Linear(c_out, 2 * c_out, bias=False)
        self.c_proj = nn.Linear(c_out, c_out, bias=False)
        self.ln_q_c = nn.LayerNorm(c_out // self.n_head)
        self.ln_k_c = nn.LayerNorm(c_out // self.n_head)
        self.wpe_c = nn.Embedding(MAX_LENGTHS["component"], c_out)

        self.q_linear_r = nn.Linear(c_out, c_out, bias=False)
        self.kv_linear_r = nn.Linear(c_out, 2 * c_out, bias=False)
        self.r_proj = nn.Linear(c_out, c_out, bias=False)
        self.ln_q_r = nn.LayerNorm(c_out // self.n_head)
        self.ln_k_r = nn.LayerNorm(c_out // self.n_head)
        self.wpe_r = nn.Embedding(MAX_LENGTHS["radical"], c_out)

        self.layer_norm = nn.LayerNorm(c_out, bias=False, eps=1e-6)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def style_aggregation(
        self,
        ids,
        features,
        query_projection,
        key_value_projection,
        query_norm,
        key_norm,
        position_embedding,
    ):
        ids = ids + position_embedding.weight[: ids.shape[1]]
        query = query_projection(ids)
        query = query.reshape(
            query.shape[0], query.shape[1], self.n_head, -1
        ).transpose(1, 2)

        key, value = key_value_projection(features).split(self.c_out, dim=2)
        key = key.reshape(
            key.shape[0], key.shape[1], self.n_head, -1
        ).transpose(1, 2)
        value = value.reshape(
            value.shape[0], value.shape[1], self.n_head, -1
        ).transpose(1, 2)
        query = query_norm(query)
        key = key_norm(key)

        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        return output.transpose(1, 2).reshape(
            output.shape[0], output.shape[2], -1
        )

    @staticmethod
    def length_mask(lengths, max_length):
        return (
            torch.arange(max_length, device=lengths.device)[None, :]
            < lengths[:, None]
        )

    def forward(
        self,
        style,
        component_embedding,
        radical_embedding,
        similarity,
        component_lengths,
        radical_lengths,
    ):
        component_mask = self.length_mask(
            component_lengths, component_embedding.shape[1]
        )
        radical_mask = self.length_mask(
            radical_lengths, radical_embedding.shape[1]
        )
        style_summary = torch.einsum("bnfc,bn->bfc", style, similarity)
        style_features = style.flatten(1, 2)

        component_context = self.style_aggregation(
            component_embedding,
            style_features,
            self.q_linear_c,
            self.kv_linear_c,
            self.ln_q_c,
            self.ln_k_c,
            self.wpe_c,
        )
        component_context = self.c_proj(component_context)
        component_context = component_context.masked_fill(
            ~component_mask[..., None], 0
        )

        radical_context = self.style_aggregation(
            radical_embedding,
            style_features,
            self.q_linear_r,
            self.kv_linear_r,
            self.ln_q_r,
            self.ln_k_r,
            self.wpe_r,
        )
        radical_context = self.r_proj(radical_context)
        radical_context = radical_context.masked_fill(
            ~radical_mask[..., None], 0
        )

        context = torch.cat(
            (style_summary, radical_context, component_context), dim=1
        )
        style_mask = torch.ones(
            style_summary.shape[:2], dtype=torch.bool, device=style.device
        )
        context_mask = torch.cat(
            (style_mask, radical_mask, component_mask), dim=1
        )
        return self.layer_norm(context), context_mask
