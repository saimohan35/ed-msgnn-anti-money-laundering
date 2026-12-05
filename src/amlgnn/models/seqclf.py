"""Sequence-family baselines: ``seq_scratch`` and ``seq_pretrained``.

``seq_scratch``: the behaviour-model transformer architecture with no pretraining. For each endpoint of the seed
transaction the input is ``[profile token, last 32 events strictly before the seed's time key, the seed's own
event as a target token]`` (histories built exactly as for the behaviour model, time inputs from the view's time key); the
state at the target token of both endpoints, concatenated with the seed features, goes to a classification head.

``seq_pretrained``: frozen behaviour-model states and surprise (cache) + ``hist_len`` + seed features -> MLP.

Neither reads ``y`` or ``injected``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from amlgnn.models import behaviour as bh
from amlgnn.models.layers import mlp
from amlgnn.sequences import ROLE_RECEIVER, ROLE_SENDER, EventIndex


class SeqScratch(nn.Module):
    def __init__(self, p_dim: int, seed_dim: int, n_fmt: int, d: int = 64, L: int = bh.L_CONTEXT, heads: int = 4,
                 ff: int = 128, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.L, self.d = L, d
        vocab = dict(bh.IN_VOCAB, fmt=n_fmt)
        self.emb = nn.ModuleDict({c: nn.Embedding(vocab[c], d) for c in bh.COLS})
        self.pos = nn.Embedding(L + 1, d)  # recency rank; index L = the target token
        self.profile_mlp = mlp(p_dim, d, d, dropout)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.head = mlp(2 * d + seed_dim, d, 1, dropout)
        self.register_buffer("causal", torch.triu(torch.ones(L + 2, L + 2, dtype=torch.bool), 1), persistent=False)
        self.register_buffer("rank", torch.arange(L - 1, -1, -1), persistent=False)

    def encode(self, ctx: torch.Tensor, valid: torch.Tensor, tgt: torch.Tensor, prof: torch.Tensor) -> torch.Tensor:
        B = ctx.shape[0]
        x = self.pos(self.rank)[None].expand(B, -1, -1)
        for i, c in enumerate(bh.COLS):
            x = x + self.emb[c](ctx[..., i])
        x = x * valid[..., None]
        t = self.pos.weight[self.L][None].expand(B, -1)
        for i, c in enumerate(bh.COLS):
            t = t + self.emb[c](tgt[:, i])
        seq = torch.cat([self.profile_mlp(prof)[:, None], x, t[:, None]], 1)
        zeros = torch.zeros(B, 1, dtype=torch.bool, device=ctx.device)
        pad = torch.cat([zeros, ~valid, zeros], 1)
        return self.enc(seq, mask=self.causal, src_key_padding_mask=pad)[:, -1]

    def forward(self, b: dict) -> torch.Tensor:
        z = self.encode(b["ctx"], b["valid"], b["tgt"], b["prof"])
        B = z.shape[0] // 2
        return self.head(torch.cat([z[:B], z[B:], b["seed_x"]], -1)).squeeze(-1)


class SeqPretrained(nn.Module):
    """Frozen behaviour-model caches (states, surprise, history length) + seed features -> MLP."""

    def __init__(self, state_dim: int, n_heads: int, seed_dim: int, d: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * state_dim + 2 * n_heads + 2 + seed_dim, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, b: dict) -> torch.Tensor:
        z = torch.cat([b["state_src"], b["state_dst"], b["surp_src"], b["surp_dst"], b["hist"], b["seed_x"]], -1)
        return self.net(z).squeeze(-1)


# --------------------------------------------------------------------------- batch builders


class SeqBatcher:
    """Histories for the seed endpoints: positions of each seed's two events in the flat event list."""

    def __init__(self, ev: EventIndex, tok: bh.Tokens, n_tx: int):
        self.ev, self.tok = ev, tok
        self.pos_src = np.empty(n_tx, np.int64)
        self.pos_dst = np.empty(n_tx, np.int64)
        pos = np.arange(len(ev.row_id))
        s, r = ev.role == ROLE_SENDER, ev.role == ROLE_RECEIVER
        self.pos_src[ev.row_id[s]] = pos[s]
        self.pos_dst[ev.row_id[r]] = pos[r]

    def history(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        pos = np.concatenate([self.pos_src[rows], self.pos_dst[rows]])
        g = bh.gather_batch(self.ev, self.tok, pos)
        return {"ctx": g["ctx"].astype(np.int64), "valid": g["valid"], "tgt": g["tgt"].astype(np.int64), "group": g["group"]}
