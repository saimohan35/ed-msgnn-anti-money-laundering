"""Shared neural building blocks : time encoding, focal loss, small MLPs.

No batch-dependent normalisation anywhere: LayerNorm only.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_FREQ = 8
TIME_DIM = 2 * N_FREQ
T_MIN_S, T_MAX_S = 10 * 60, 365 * 86_400  # 10 minutes ... 365 days


class TimeEncoding(nn.Module):
    """Phi(dt) in R^16: ``[sin(w_i dt), cos(w_i dt)]``, ``w_i = 2 pi / T_i``, 8 log-spaced periods; not learned.

    ``dt`` is in seconds. ``enabled=False`` (the ``no_time`` ablation) returns zeros.
    """

    def __init__(self, enabled: bool = True):
        super().__init__()
        periods = torch.logspace(math.log10(T_MIN_S), math.log10(T_MAX_S), N_FREQ)
        self.register_buffer("omega", 2 * math.pi / periods, persistent=False)
        self.enabled = enabled

    def forward(self, dt: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return dt.new_zeros(*dt.shape, TIME_DIM)
        a = dt.float()[..., None] * self.omega
        return torch.cat([torch.sin(a), torch.cos(a)], -1)


def mlp(d_in: int, d_hidden: int, d_out: int, dropout: float = 0.1, layers: int = 2) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = d_in
    for _ in range(layers - 1):
        mods += [nn.Linear(d, d_hidden), nn.GELU(), nn.Dropout(dropout)]
        d = d_hidden
    mods.append(nn.Linear(d, d_out))
    return nn.Sequential(*mods)


def focal_loss(logit: torch.Tensor, y: torch.Tensor, gamma: float = 2.0, alpha_pos: float = 0.75) -> torch.Tensor:
    """Mean binary focal loss on logits (gamma 2, alpha_pos 0.75)."""
    y = y.float()
    logit = logit.float()
    logp = F.logsigmoid(logit)
    log1mp = F.logsigmoid(-logit)
    logpt = torch.where(y > 0.5, logp, log1mp)
    pt = logpt.exp()
    alpha = torch.where(y > 0.5, torch.full_like(y, alpha_pos), torch.full_like(y, 1 - alpha_pos))
    return (-alpha * (1 - pt).clamp_min(0) ** gamma * logpt).mean()


def segment_softmax(score: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax of ``score`` (E, H) within groups ``index`` (E,), pure torch."""
    mx = torch.full((n, score.shape[1]), float("-inf"), device=score.device, dtype=score.dtype)
    mx = mx.scatter_reduce(0, index[:, None].expand_as(score), score, "amax", include_self=True)
    ex = (score - mx[index]).exp()
    den = torch.zeros((n, score.shape[1]), device=score.device, dtype=score.dtype).index_add_(0, index, ex)
    return ex / den[index].clamp_min(1e-16)


class DeviationGatedLayer(nn.Module):
    """One flow-stream layer of ED-MSGNN, in- and out-direction with separate parameters.

    For node ``i`` and neighbour ``k`` over edge ``j`` (``ex_j = [x_j || Phi(dt_j)]``, ``s_j`` the cached surprise
    of the neighbour transaction)::

        m_j   = W_m [h_k || ex_j || s_j]                              (one message per head, averaged over heads)
        e_ij  = a^T LeakyReLU(W_q h_i + W_k h_k + W_e ex_j)           (per head)
        g_j   = w^T s_j + b                                           (deviation gate, scalar, shared by heads)
        alpha = softmax_j(e_ij + g_j)
        h_i'  = LayerNorm(h_i + Dropout(MLP([sum_in alpha m || sum_out alpha m])))

    ``surprise``: ``gated`` (default), ``feature`` (``s_j`` in the message, no gate) or ``none`` (``s_j`` nowhere;
    the layer then never reads ``es``). Nodes without neighbours in a direction get a zero aggregate.
    """

    def __init__(self, d: int, x_dim: int, s_dim: int, heads: int = 4, surprise: str = "gated", dropout: float = 0.1):
        super().__init__()
        if surprise not in ("gated", "feature", "none"):
            raise ValueError(f"surprise must be gated|feature|none, got {surprise!r}")
        if d % heads:
            raise ValueError("d must be divisible by heads")
        self.d, self.H, self.dh, self.surprise = d, heads, d // heads, surprise
        e_dim = x_dim + TIME_DIM
        m_in = d + e_dim + (s_dim if surprise != "none" else 0)

        def per_dir(make):
            return nn.ModuleList(make() for _ in range(2))  # 0 = in, 1 = out

        self.w_m = per_dir(lambda: nn.Linear(m_in, heads * d))
        self.w_q = per_dir(lambda: nn.Linear(d, d, bias=False))
        self.w_k = per_dir(lambda: nn.Linear(d, d, bias=False))
        self.w_e = per_dir(lambda: nn.Linear(e_dim, d, bias=False))
        self.a = nn.ParameterList(nn.Parameter(torch.randn(heads, self.dh) * self.dh ** -0.5) for _ in range(2))
        self.gate = per_dir(lambda: nn.Linear(s_dim, 1)) if surprise == "gated" else None
        self.mix = mlp(2 * d, d, d, dropout)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def _direction(self, k: int, h: torch.Tensor, nbr: torch.Tensor, tgt: torch.Tensor, ex: torch.Tensor,
                   es: torch.Tensor | None, edge_mask: torch.Tensor | None = None) -> torch.Tensor:
        n, E = h.shape[0], nbr.shape[0]
        hk = h[nbr]
        msg_in = [hk, ex] + ([es] if self.surprise != "none" else [])
        m = self.w_m[k](torch.cat(msg_in, -1)).view(E, self.H, self.d)
        q = self.w_q[k](h)[tgt].view(E, self.H, self.dh)
        key = self.w_k[k](hk).view(E, self.H, self.dh)
        ee = self.w_e[k](ex).view(E, self.H, self.dh)
        score = (F.leaky_relu(q + key + ee, 0.2) * self.a[k]).sum(-1)  # (E, H)
        if self.gate is not None:
            score = score + self.gate[k](es)  # (E, 1) broadcast over heads
        alpha = segment_softmax(score, tgt, n)
        if edge_mask is not None:  # explainer hook: message of edge j scaled by m_j in [0, 1]; None = unchanged
            alpha = alpha * edge_mask[:, None].to(alpha.dtype)
        out = (alpha[..., None] * m).mean(1)  # average over heads
        return out.new_zeros(n, self.d).index_add_(0, tgt, out)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, ex: torch.Tensor, es: torch.Tensor | None,
                edge_mask: torch.Tensor | None = None) -> torch.Tensor:
        src, dst = edge_index
        agg_in = self._direction(0, h, src, dst, ex, es, edge_mask)   # neighbour = sender, target = receiver
        agg_out = self._direction(1, h, dst, src, ex, es, edge_mask)  # neighbour = receiver, target = sender
        return self.norm(h + self.drop(self.mix(torch.cat([agg_in, agg_out], -1))))
