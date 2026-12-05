"""ED-MSGNN: flow, pair, behaviour and semantic streams with gated fusion.

Batch keys read per stream (a stream that is off never touches its keys, so label-/surprise-/text-free runs are
guaranteed by construction, and the unit tests check it by filling the unread tensors with NaN):

* flow: ``node_p`` (V, P) [+ ``node_text`` (V, D) if the semantic stream is on], ``edge_x`` (E, F_t), ``edge_dt`` (E,),
  ``edge_index`` (2, E), ``seed_x`` (B, F_s), ``seed_src`` / ``seed_dst`` (B,), and ``edge_surp`` (E, S) unless
  ``surprise == "none"``.
* pair: ``pair_amt``, ``pair_same``, ``pair_fmt``, ``pair_dt``, ``pair_valid`` (B, k) and ``pair_cnt`` (B,).
* behaviour (cache): ``state_src``, ``state_dst`` (B, 64), ``surp_src``, ``surp_dst`` (B, H), ``hist`` (B, 2).
  behaviour (scratch): ``ctx``, ``valid``, ``tgt``, ``prof`` as for ``seq_scratch``.
* semantic: ``node_text`` (V, D) and ``seed_src`` / ``seed_dst``.

``forward`` returns logits (B,); the fusion weights of the last call are kept in ``last_beta`` (B, n_streams).
No model code reads ``y`` or ``injected``; LayerNorm only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from amlgnn.models.layers import TIME_DIM, DeviationGatedLayer, TimeEncoding, mlp
from amlgnn.models.seqclf import SeqScratch

STREAMS = ("flow", "pair", "beh", "sem")
PAIR_K = 8
PAIR_HIDDEN = 32


@dataclass
class EDConfig:
    d: int = 64
    layers: int = 2
    heads: int = 4
    dropout: float = 0.1
    streams: tuple[str, ...] = STREAMS
    surprise: str = "gated"      # gated | feature | none (flow stream only)
    fusion: str = "gate"         # gate | concat
    time: bool = True            # False: Phi == 0 (edmsgnn_no_time)
    beh_kind: str = "cache"      # cache (frozen behaviour-model outputs) | scratch (jointly trained sequence encoder)

    def __post_init__(self) -> None:
        if not self.streams or any(s not in STREAMS for s in self.streams):
            raise ValueError(f"streams must be a non-empty subset of {STREAMS}, got {self.streams}")
        if self.fusion not in ("gate", "concat"):
            raise ValueError(f"fusion must be gate|concat, got {self.fusion!r}")
        if self.beh_kind not in ("cache", "scratch"):
            raise ValueError(f"beh_kind must be cache|scratch, got {self.beh_kind!r}")
        self.streams = tuple(s for s in STREAMS if s in self.streams)  # canonical order


@dataclass
class EDDims:
    p_dim: int
    seed_dim: int
    edge_dim: int = 0
    surp_dim: int = 12          # 2 * n_heads of the behaviour model
    text_dim: int = 32
    state_dim: int = 64
    n_beh_heads: int = 6
    n_fmt: int = 4


class PairStream(nn.Module):
    """``MLP([GRU_32(last k pair transactions) || log1p(prior pair count)])``; an empty history uses a learned vector."""

    def __init__(self, n_fmt: int, d: int, time: bool, dropout: float):
        super().__init__()
        self.n_fmt = n_fmt
        self.phi = TimeEncoding(time)
        self.gru = nn.GRU(2 + n_fmt + TIME_DIM, PAIR_HIDDEN, batch_first=True)
        self.empty = nn.Parameter(torch.zeros(PAIR_HIDDEN))
        self.out = mlp(PAIR_HIDDEN + 1, d, d, dropout)

    def forward(self, b: dict) -> torch.Tensor:
        valid = b["pair_valid"]
        item = torch.cat([b["pair_amt"][..., None], b["pair_same"][..., None].float(),
                          F.one_hot(b["pair_fmt"].clamp_min(0), self.n_fmt).float(), self.phi(b["pair_dt"])], -1)
        item = item * valid[..., None]
        _, h = self.gru(item)
        h = torch.where(valid.any(1, keepdim=True), h[0], self.empty.to(h.dtype).expand_as(h[0]))
        return self.out(torch.cat([h, b["pair_cnt"][:, None].to(h.dtype)], -1))


class EDMSGNN(nn.Module):
    def __init__(self, cfg: EDConfig, dims: EDDims):
        super().__init__()
        self.cfg, self.dims = cfg, dims
        d, st = cfg.d, set(cfg.streams)
        self.on = {s: s in st for s in STREAMS}
        self.use_edge_surp = self.on["flow"] and cfg.surprise != "none" and cfg.layers > 0
        self.phi = TimeEncoding(cfg.time)
        node_in = dims.p_dim + (dims.text_dim if self.on["sem"] else 0)
        if self.on["flow"]:
            self.node_init = mlp(node_in, d, d, cfg.dropout)
            self.flow = nn.ModuleList(
                DeviationGatedLayer(d, dims.edge_dim, dims.surp_dim, cfg.heads, cfg.surprise, cfg.dropout)
                for _ in range(cfg.layers))
            self.flow_out = mlp(2 * d + dims.seed_dim, d, d, cfg.dropout)
        if self.on["pair"]:
            self.pair = PairStream(dims.n_fmt, d, cfg.time, cfg.dropout)
        if self.on["beh"]:
            if cfg.beh_kind == "cache":
                self.beh = mlp(2 * dims.state_dim + 2 * dims.n_beh_heads + 2, d, d, cfg.dropout)
            else:
                self.seq = SeqScratch(dims.p_dim, dims.seed_dim, dims.n_fmt, d=d)
                self.seq.head = nn.Identity()  # only its encoder is used here
                self.beh = mlp(2 * d, d, d, cfg.dropout)
        if self.on["sem"]:
            self.sem = mlp(2 * dims.text_dim, d, d, cfg.dropout)
        self.proj = nn.ModuleDict({s: nn.Linear(d, d) for s in cfg.streams})
        n = len(cfg.streams)
        if cfg.fusion == "gate":
            self.gate = mlp(n * d, d, n, cfg.dropout)
        else:
            self.merge = nn.Sequential(nn.Linear(n * d, d), nn.GELU())
        self.head = mlp(d, d, 1, cfg.dropout)
        self.last_beta: torch.Tensor | None = None

    # ------------------------------------------------------------------ streams

    def _flow(self, b: dict) -> torch.Tensor:
        parts = [b["node_p"]] + ([b["node_text"]] if self.on["sem"] else [])
        h = self.node_init(torch.cat(parts, -1))
        ex = torch.cat([b["edge_x"], self.phi(b["edge_dt"])], -1) if len(self.flow) else None
        es = b["edge_surp"] if self.use_edge_surp else None
        mask = b.get("edge_mask")  # optional (E,) in [0, 1], used only by the edge-mask explainer; 0 == edge removed
        for layer in self.flow:
            h = layer(h, b["edge_index"], ex, es, mask)
        return self.flow_out(torch.cat([h[b["seed_src"]], h[b["seed_dst"]], b["seed_x"]], -1))

    def _beh(self, b: dict) -> torch.Tensor:
        if self.cfg.beh_kind == "cache":
            return self.beh(torch.cat([b["state_src"], b["state_dst"], b["surp_src"], b["surp_dst"], b["hist"]], -1))
        z = self.seq.encode(b["ctx"], b["valid"], b["tgt"], b["prof"])
        B = z.shape[0] // 2
        return self.beh(torch.cat([z[:B], z[B:]], -1))

    def _sem(self, b: dict) -> torch.Tensor:
        t = b["node_text"]
        return self.sem(torch.cat([t[b["seed_src"]], t[b["seed_dst"]]], -1))

    def forward(self, b: dict) -> torch.Tensor:
        z = []
        for s in self.cfg.streams:
            raw = {"flow": lambda: self._flow(b), "pair": lambda: self.pair(b), "beh": lambda: self._beh(b),
                   "sem": lambda: self._sem(b)}[s]()
            z.append(self.proj[s](raw))
        if self.cfg.fusion == "gate":
            beta = torch.softmax(self.gate(torch.cat(z, -1)).float(), -1)
            fused = (beta.to(z[0].dtype)[..., None] * torch.stack(z, 1)).sum(1)
        else:
            beta = z[0].new_full((z[0].shape[0], len(z)), 1.0 / len(z)).float()  # no gate: uniform placeholder
            fused = self.merge(torch.cat(z, -1))
        self.last_beta = beta.detach()
        return self.head(fused).squeeze(-1)


# --------------------------------------------------------------------------- loss


def rank_loss(logit: torch.Tensor, y: torch.Tensor, pair_id: torch.Tensor) -> torch.Tensor:
    """``mean log(1 + exp(s_n - s_p))`` over positive/negative seed pairs that share a ``pair_id`` in the batch.

    Zero (with a graph connection to ``logit``) when the batch holds no such pair.
    """
    pos = y > 0.5
    mask = pos[:, None] & ~pos[None, :] & (pair_id[:, None] == pair_id[None, :])
    if not bool(mask.any()):
        return logit.float().sum() * 0.0
    s = logit.float()
    return F.softplus(s[None, :] - s[:, None])[mask].mean()


def make_aux_loss(pair_id: np.ndarray, lam: float):
    """Hook for ``train.fit``: ``lam * L_rank`` on the batch's rows (``pair_id`` is global, indexed by row)."""
    pid = torch.from_numpy(np.ascontiguousarray(pair_id).astype(np.int64))

    def aux(logit: torch.Tensor, rows: np.ndarray, y: torch.Tensor) -> torch.Tensor:
        return lam * rank_loss(logit, y, pid[torch.from_numpy(rows)].to(logit.device))

    return aux
