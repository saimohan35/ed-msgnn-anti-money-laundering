"""GNN baselines on the causal temporal neighbourhoods.

All models: hidden 64, 2 layers, node input ``MLP(P(acc))``, edge input = T features of the neighbour
transaction + ``Phi(edge_dt)``, readout ``MLP([h_src, h_dst, x_seed])``. Batches come from
``sampler.collate`` with ``seed_x`` set by the caller. No model reads ``y`` or ``injected``; none uses
batch-dependent normalisation.

Batch keys used: ``node_p`` (V, P), ``edge_x`` (E, F_t), ``edge_dt`` (E,), ``edge_index`` (2, E),
``edge_seed`` (E,), ``seed_x`` (B, F_s), ``seed_src`` / ``seed_dst`` (B,).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GINEConv, PNAConv, SAGEConv

from amlgnn.models.layers import TIME_DIM, TimeEncoding, mlp, segment_softmax


class _Base(nn.Module):
    """Node/edge encoders and the edge readout shared by all baselines."""

    bidirected = False  # True: edge features get a direction flag and the graph is doubled

    def __init__(self, p_dim: int, edge_dim: int, seed_dim: int, d: int = 64, layers: int = 2,
                 dropout: float = 0.1, time: bool = True):
        super().__init__()
        self.d, self.n_layers = d, layers
        self.phi = TimeEncoding(time)
        self.node_mlp = mlp(p_dim, d, d, dropout)
        self.edge_in = nn.Linear(edge_dim + TIME_DIM + (1 if self.bidirected else 0), d)
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.readout = mlp(2 * d + seed_dim, d, 1, dropout)

    def edge_attr(self, b: dict, flag: float | None = None) -> torch.Tensor:
        raw = torch.cat([b["edge_x"], self.phi(b["edge_dt"])], -1)
        if flag is not None:
            raw = torch.cat([raw, raw.new_full((raw.shape[0], 1), flag)], -1)
        return F.gelu(self.edge_in(raw))

    def message_passing(self, h: torch.Tensor, b: dict, ea: torch.Tensor, l: int) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, b: dict) -> torch.Tensor:
        h = self.node_mlp(b["node_p"])
        ea = None if self.bidirected else self.edge_attr(b)  # bidirected models build flagged copies themselves
        for l in range(self.n_layers):
            m = self.message_passing(h, b, ea, l)
            h = self.norms[l](h + self.drop(F.gelu(m)))
        z = torch.cat([h[b["seed_src"]], h[b["seed_dst"]], b["seed_x"]], -1)
        return self.readout(z).squeeze(-1)


def _flip(ei: torch.Tensor) -> torch.Tensor:
    return ei.flip(0)


class SAGE(_Base):
    """GraphSAGE mean aggregation over in- and out-neighbours; edge features ignored in messages."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.convs = nn.ModuleList(SAGEConv(self.d, self.d, aggr="mean") for _ in range(self.n_layers))

    def message_passing(self, h, b, ea, l):
        ei = b["edge_index"]
        return self.convs[l](h, torch.cat([ei, _flip(ei)], 1))


class GATEdge(_Base):
    """``GATConv`` with ``edge_dim`` on a bidirected copy; direction flag appended to the edge features."""

    bidirected = True

    def __init__(self, *a, heads: int = 4, **kw):
        super().__init__(*a, **kw)
        self.convs = nn.ModuleList(
            GATConv(self.d, self.d // heads, heads=heads, edge_dim=self.d, add_self_loops=True, dropout=0.0)
            for _ in range(self.n_layers))

    def message_passing(self, h, b, ea, l):
        ei = b["edge_index"]
        ea_f = self.edge_attr(b, 0.0)
        ea_r = self.edge_attr(b, 1.0)
        return self.convs[l](h, torch.cat([ei, _flip(ei)], 1), torch.cat([ea_f, ea_r], 0))


class MultiGIN(_Base):
    """``GINEConv`` with separate in/out passes summed (reverse message passing)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)

        def conv():
            return GINEConv(nn.Sequential(nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, self.d)),
                            edge_dim=self.d)

        self.conv_in = nn.ModuleList(conv() for _ in range(self.n_layers))
        self.conv_out = nn.ModuleList(conv() for _ in range(self.n_layers))

    def message_passing(self, h, b, ea, l):
        ei = b["edge_index"]
        return self.conv_in[l](h, ei, ea) + self.conv_out[l](h, _flip(ei), ea)


class MultiPNA(_Base):
    """``PNAConv`` with separate in/out passes; ``deg_in`` / ``deg_out`` are train-split degree histograms."""

    def __init__(self, *a, deg_in: torch.Tensor, deg_out: torch.Tensor, **kw):
        super().__init__(*a, **kw)

        def conv(deg):
            return PNAConv(self.d, self.d, aggregators=["mean", "min", "max", "std"],
                           scalers=["identity", "amplification", "attenuation"], deg=deg, edge_dim=self.d,
                           towers=4, pre_layers=1, post_layers=1, divide_input=False)

        self.conv_in = nn.ModuleList(conv(deg_in) for _ in range(self.n_layers))
        self.conv_out = nn.ModuleList(conv(deg_out) for _ in range(self.n_layers))

    def message_passing(self, h, b, ea, l):
        ei = b["edge_index"]
        return self.conv_in[l](h, ei, ea) + self.conv_out[l](h, _flip(ei), ea)


class TGAT(_Base):
    """TGAT-style temporal attention: keys and values carry the functional time encoding of the edge age.

    Separate in/out attention per layer, 4 heads, softmax over each node's neighbours (pure torch).
    """

    def __init__(self, *a, heads: int = 4, **kw):
        super().__init__(*a, **kw)
        d, H = self.d, heads
        self.H, self.dh = H, d // H
        self.q = nn.ModuleList(nn.ModuleList(nn.Linear(d, d) for _ in range(2)) for _ in range(self.n_layers))
        self.k = nn.ModuleList(nn.ModuleList(nn.Linear(2 * d, d) for _ in range(2)) for _ in range(self.n_layers))
        self.v = nn.ModuleList(nn.ModuleList(nn.Linear(2 * d, d) for _ in range(2)) for _ in range(self.n_layers))
        self.out = nn.ModuleList(nn.Linear(2 * d, d) for _ in range(self.n_layers))

    def _attend(self, l: int, k: int, h, src, dst, ea):
        """Messages flow ``src -> dst``; ``ea`` is the edge encoding (already contains Phi(dt))."""
        n = h.shape[0]
        q = self.q[l][k](h)[dst].view(-1, self.H, self.dh)
        kv_in = torch.cat([h[src], ea], -1)
        key = self.k[l][k](kv_in).view(-1, self.H, self.dh)
        val = self.v[l][k](kv_in).view(-1, self.H, self.dh)
        score = (q * key).sum(-1) / self.dh ** 0.5
        a = segment_softmax(score, dst, n)
        msg = (a[..., None] * val).reshape(-1, self.d)
        return msg.new_zeros(n, self.d).index_add_(0, dst, msg)  # msg dtype: softmax may leave half precision under AMP

    def message_passing(self, h, b, ea, l):
        s, t = b["edge_index"]
        agg_in = self._attend(l, 0, h, s, t, ea)
        agg_out = self._attend(l, 1, h, t, s, ea)
        return self.out[l](torch.cat([agg_in, agg_out], -1))


class GraphTransformer(nn.Module):
    """FraudGT-style: a transformer over the seed's sampled edges as tokens with attention bias from edge attributes.

    Token = ``[x_j, Phi(dt_j), P(src_j), P(dst_j), is_seed_endpoint flags]``; the seed transaction is an extra
    first token (its features ``x_seed`` and endpoint profiles, no time). Attention bias per head: a learned
    scalar chosen by the structural relation of the two edges (share sender, share receiver, head-to-tail,
    tail-to-head) and by the log-age gap bucket of the two edges. The prediction is read from the seed token.
    """

    def __init__(self, p_dim: int, edge_dim: int, seed_dim: int, d: int = 64, layers: int = 2,
                 dropout: float = 0.1, time: bool = True, heads: int = 4, max_edges: int = 512):
        super().__init__()
        self.d, self.H, self.max_edges = d, heads, max_edges
        self.phi = TimeEncoding(time)
        self.node_mlp = mlp(p_dim, d, d, dropout)
        self.edge_tok = mlp(edge_dim + TIME_DIM + 2 * d + 4, d, d, dropout)
        self.seed_tok = mlp(seed_dim + 2 * d, d, d, dropout)
        self.rel_bias = nn.Embedding(16 * 8, heads)
        nn.init.zeros_(self.rel_bias.weight)
        self.attn = nn.ModuleList(nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True) for _ in range(layers))
        self.ff = nn.ModuleList(mlp(d, 2 * d, d, dropout) for _ in range(layers))
        self.n1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.n2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.readout = mlp(d, d, 1, dropout)

    def forward(self, b: dict) -> torch.Tensor:
        B = b["seed_src"].shape[0]
        dev = b["edge_x"].device
        h = self.node_mlp(b["node_p"])
        ei, es = b["edge_index"], b["edge_seed"]
        E = ei.shape[1]
        # slot of each edge within its seed
        order = torch.argsort(es, stable=True)
        es_s = es[order]
        counts = torch.bincount(es_s, minlength=B)
        starts = torch.cumsum(counts, 0) - counts
        slot = torch.arange(E, device=dev) - starts[es_s]
        keep = slot < self.max_edges
        order, es_s, slot = order[keep], es_s[keep], slot[keep]
        s_loc, t_loc = ei[0][order], ei[1][order]
        seed_src, seed_dst = b["seed_src"][es_s], b["seed_dst"][es_s]
        flags = torch.stack([s_loc == seed_src, s_loc == seed_dst, t_loc == seed_src, t_loc == seed_dst], -1).float()
        tok = self.edge_tok(torch.cat([b["edge_x"][order], self.phi(b["edge_dt"][order]), h[s_loc], h[t_loc], flags], -1))
        M = int(slot.max().item()) + 1 if len(slot) else 1
        X = tok.new_zeros(B, M + 1, self.d)
        X[:, 0] = self.seed_tok(torch.cat([b["seed_x"], h[b["seed_src"]], h[b["seed_dst"]]], -1))
        X[es_s, slot + 1] = tok
        pad = torch.ones(B, M + 1, dtype=torch.bool, device=dev)
        pad[:, 0] = False
        pad[es_s, slot + 1] = False
        # relation + age-gap bias, (B, M+1, M+1) codes
        S = torch.full((B, M + 1), -1, dtype=torch.long, device=dev)
        T = torch.full((B, M + 1), -1, dtype=torch.long, device=dev)
        S[es_s, slot + 1], T[es_s, slot + 1] = s_loc, t_loc
        age = torch.zeros(B, M + 1, device=dev)
        age[es_s, slot + 1] = torch.log1p(b["edge_dt"][order].float() / 60.0)
        rel = ((S[:, :, None] == S[:, None, :]).long() + 2 * (T[:, :, None] == T[:, None, :]).long()
               + 4 * (T[:, :, None] == S[:, None, :]).long() + 8 * (S[:, :, None] == T[:, None, :]).long())
        gap = (age[:, :, None] - age[:, None, :]).abs()
        gb = torch.clamp((gap * 1.0).long(), max=7)
        bias = self.rel_bias(rel * 8 + gb).permute(0, 3, 1, 2)  # (B, H, M+1, M+1)
        bias = bias.masked_fill(pad[:, None, None, :], float("-inf"))
        bias = bias.masked_fill(torch.eye(M + 1, dtype=torch.bool, device=dev)[None, None], 0.0)
        bias = bias.reshape(B * self.H, M + 1, M + 1).to(X.dtype)
        for l in range(len(self.attn)):
            a, _ = self.attn[l](X, X, X, attn_mask=bias, need_weights=False)
            X = self.n1[l](X + self.drop(a))
            X = self.n2[l](X + self.drop(self.ff[l](X)))
        return self.readout(X[:, 0]).squeeze(-1)


def degree_histograms(batches, max_deg: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Histograms of in- and out-degree over local nodes of sampled train graphs (input of ``PNAConv``)."""
    hi = torch.zeros(max_deg + 1, dtype=torch.long)
    ho = torch.zeros(max_deg + 1, dtype=torch.long)
    for b in batches:
        n = b["node_p"].shape[0]
        ei = b["edge_index"]
        din = torch.bincount(ei[1], minlength=n).clamp(max=max_deg)
        dout = torch.bincount(ei[0], minlength=n).clamp(max=max_deg)
        hi += torch.bincount(din, minlength=max_deg + 1)
        ho += torch.bincount(dout, minlength=max_deg + 1)
    return hi, ho


MODELS = {"sage": SAGE, "gat_edge": GATEdge, "multi_gin": MultiGIN, "multi_pna": MultiPNA, "multi_pna_tab": MultiPNA,
          "tgat": TGAT, "graph_tf": GraphTransformer}
