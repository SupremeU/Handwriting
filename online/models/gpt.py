"""
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F
from models.gmm import get_seq_from_gmm

class DropKeyMask(nn.Module):

    def __init__(self, mask_ratio=0.1, is_causal=False, dtype=bool) -> None:
        super().__init__()
        self.p = 1 - mask_ratio
        self.is_causal = is_causal
        self.dtype = dtype
        self.delta = -1e12

    def _check_row(self, mask: torch.Tensor):
        nr, nc = mask.shape[-2:]
        if self.is_causal:
            mask[..., 0, 0] = 1

        droped_row = mask.sum(-1, dtype=torch.bool).flatten()
        droped_row = droped_row.logical_not_().argwhere().flatten()
        if droped_row.shape[-1] > 0:
            droped_col = droped_row % nc
            mask.reshape(-1, nc)[droped_row, droped_col] = True

    def __call__(self, *size, device=None) -> torch.Tensor:
        if not self.training and self.p == 1:
            return None
        mask = torch.ones(size, dtype=torch.bool, device=device)
        if self.training:
            mask.bernoulli_(self.p)
        if self.is_causal:
            mask.tril_(diagonal=0)
        self._check_row(mask)

        if self.dtype != bool:
            mask = (~mask).type(self.dtype).mul_(self.delta)
        return mask


def combine_attention_masks(drop_mask, valid_mask):
    mask = valid_mask if drop_mask is None else valid_mask & drop_mask
    empty_rows = ~mask.any(dim=-1, keepdim=True)
    first_valid = valid_mask & (valid_mask.cumsum(dim=-1) == 1)
    return mask | (empty_rows & first_valid)


class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(F, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size))
        self.dropkey_mask = DropKeyMask(config.dropout, is_causal=True)
        self.ln_q = nn.LayerNorm(self.n_embd // self.n_head)
        self.ln_k = nn.LayerNorm(self.n_embd // self.n_head)

    def forward(self, x, key_mask=None):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q, k = self.ln_q(q), self.ln_k(k)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            if key_mask is None:
                mask = self.dropkey_mask(1, 1, T, T, device=x.device)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            else:
                causal_mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril_()
                valid_mask = causal_mask[None, None] & key_mask[:, None, None, :]
                invalid_queries = ~key_mask[:, None, :, None]
                diagonal = torch.eye(T, dtype=torch.bool, device=x.device)[None, None]
                valid_mask = valid_mask | (invalid_queries & diagonal)
                drop_mask = self.dropkey_mask(1, 1, T, T, device=x.device)
                mask = combine_attention_masks(drop_mask, valid_mask)
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask
                )
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            mask = self.bias[:, :, :T, :T].bool()
            if key_mask is not None:
                mask = mask & key_mask[:, None, None, :]
                invalid_queries = ~key_mask[:, None, :, None]
                diagonal = torch.eye(T, dtype=torch.bool, device=x.device)[None, None]
                mask = mask | (invalid_queries & diagonal)
            att = att.masked_fill(~mask, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).reshape(B, T, C)  # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class CrossAttention(CausalSelfAttention):

    def __init__(self, config):
        super().__init__(config)
        assert self.flash, 'CrossAttention: use PyTorch >= 2.0 for Flash Attention'
        del self.attn_dropout
        # query
        self.c_attn = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # key, value projections for all heads, but in a batch
        self.s_attn = nn.Linear(config.n_embd, 2 * config.n_embd, bias=config.bias)
        self.dropkey_mask = DropKeyMask(config.dropout, is_causal=False)

    def forward(self, x, style, style_mask=None):
        B, T_x, C = x.size()
        T_s = style.shape[1]

        q, (k, v, ) = self.c_attn(x), self.s_attn(style).chunk(2, dim=-1)
        q = q.view(B, T_x, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T_s, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T_s, self.n_head, C // self.n_head).transpose(1, 2)
        q, k = self.ln_q(q), self.ln_k(k)

        drop_mask = self.dropkey_mask(1, 1, T_x, T_s, device=x.device)
        if style_mask is None:
            mask = drop_mask
        else:
            valid_mask = style_mask[:, None, None, :]
            mask = combine_attention_masks(drop_mask, valid_mask)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, T_x, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Block2(Block):

    def __init__(self, config):
        super().__init__(config)
        self.attn_cross = CrossAttention(config)
        self.ln_3 = nn.LayerNorm(config.n_embd, bias=config.bias)

    def forward(self, x, style, sequence_mask=None, style_mask=None):
        x = x + self.attn(self.ln_1(x), key_mask=sequence_mask)
        x = x + self.attn_cross(
            self.ln_3(x), style, style_mask=style_mask
        )
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 1000
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.1
    bias: bool = True  # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.block_size is not None
        self.config = config
        self.SeqtoEmb = SeqtoEmb(hid_dim=config.n_embd)
        self.EmbtoSeq = EmbtoSeq(hid_dim=config.n_embd)
        self.transformer = nn.ModuleDict(dict(
            wpe=nn.Embedding(config.block_size, config.n_embd),
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block2(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd, bias=config.bias),
        ))
        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        # report number of parameters
        print(f"nanogpt: number of parameters: {self.get_num_params() / 1e6:.2f}M")

    def get_num_params(self, non_embedding=True):
        """
                Return the number of parameters in the model.
                For non-embedding count (default), the position embeddings get subtracted.
                """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        seq_emb,
        style,
        embeddings=None,
        style_mask=None,
        embedding_mask=None,
    ):
        b, t, _ = seq_emb.size()
        t += embeddings.shape[1]
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=style.device)  # shape (t)

        # forward the GPT model itself
        tok_emb = seq_emb  # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos)  # position embeddings of shape (t, n_embd)
        tok_emb = tok_emb.to(style.device)
        if embeddings is not None:
            tok_emb = torch.cat((embeddings, tok_emb), dim=1)

        sequence_mask = None
        if embedding_mask is not None:
            sequence_mask = torch.cat(
                (
                    embedding_mask,
                    torch.ones(
                        b,
                        seq_emb.shape[1],
                        dtype=torch.bool,
                        device=seq_emb.device,
                    ),
                ),
                dim=1,
            )

        # x = self.transformer.drop(tok_emb + pos_emb)
        t = embeddings.shape[1]
        x = tok_emb + pos_emb
        x[:, t:, :] = self.transformer.drop(x[:, t:, :])
        for block in self.transformer.h:
            x = block(
                x,
                style,
                sequence_mask=sequence_mask,
                style_mask=style_mask,
            )
        # B, T, C
        x = self.transformer.ln_f(x)
        return x

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:, :, :block_size, :block_size]

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [{'params': decay_params, 'weight_decay': weight_decay}, {'params': nodecay_params, 'weight_decay': 0.0}]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt)  # per second
        flops_promised = 312e12  # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        x_style,
        embeddings=None,
        temperature=1.0,
        sample=True,
        top_k=None,
        step_range=range,
        style_mask=None,
        embedding_mask=None,
    ):
        """
            Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
            the sequence max_new_tokens times, feeding the predictions back into the model each time.
            Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        b, _, n_embd = x_style.size()
        all_traj = torch.zeros(b, max_new_tokens, 5, device=x_style.device)  # [B, T, 3]
        for i in step_range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence

            logits = self(
                idx_cond,
                x_style,
                embeddings,
                style_mask=style_mask,
                embedding_mask=embedding_mask,
            )  # torch.Size([4, 305, 256])
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature  # torch.Size([4, 256])
            gmm_pred = self.EmbtoSeq(logits)  # logits: [B, D] → GMM 参数: [B, ...]
            traj = get_seq_from_gmm(gmm_pred)  # [B, 3]，例如 Δx, Δy, pen_state
            pen_state = traj[:, 2:]

            all_traj[:, i] = traj
            if (pen_state[:, -1] == 1).sum() == b:
                break
            seq_emb = self.SeqtoEmb(traj.unsqueeze(1))  # [B, 1, D]
            idx = torch.cat((idx, seq_emb), dim=1)
        return all_traj

'''
project the handwriting sequences to the transformer hidden space
'''
class SeqtoEmb(nn.Module):
    def __init__(self, hid_dim, dropout=0.1):
        super().__init__()
        self.fc_1 = nn.Linear(5, 256)
        self.fc_2 = nn.Linear(256, hid_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, seq):
        x = self.dropout(torch.relu(self.fc_1(seq)))
        x = self.fc_2(x)
        return x

'''
project the transformer hidden space to handwriting sequences
'''
class EmbtoSeq(nn.Module):
    def __init__(self, hid_dim, dropout=0.1):
        super().__init__()
        self.fc_1 = nn.Linear(hid_dim, 256)
        self.fc_2 = nn.Linear(256, 123)
        self.dropout = nn.Dropout(dropout)

    def forward(self, seq):
        x = self.dropout(torch.relu(self.fc_1(seq)))
        x = self.fc_2(x)
        return x
