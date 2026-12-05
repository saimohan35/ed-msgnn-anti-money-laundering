"""Behaviour model: next-event prediction per account.

Pipeline
--------
1. ``tokenise``: every account event (one per endpoint of every transaction) becomes a row of small
   integer fields, from the account's own point of view. Bin edges are fitted on the train split only.
2. ``BehaviourTransformer``: profile token + the account's last ``L`` events strictly before the target's
   time key -> next-event logits for six fields.
3. ``train``: label-free next-event training on train-split events; early stopping on val-period loss.
4. ``infer``: for every event, hidden state, per-head negative log-likelihood ("surprise") of the event's
   own fields, and history length. Context is always the last ``L`` events with time key strictly
   smaller than the target's, taken with ``EventIndex.last_k`` both in training and inference.

Neither ``y`` nor ``injected`` is read in this module. The view is SANITISED: time inputs come from
``ts_min`` (minutes), never from ``ts``.

Event fields. Context events carry ``dt_in`` = gap to the previous stored event of the account (bin 0 =
first event, bin 1 = gap of zero, i.e. same minute). A *target* carries ``dt_tgt`` = gap to the last event
strictly before it: the same-minute stored order is a hash, so predicting or scoring against it would let
same-minute transactions see each other.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from amlgnn.features import _start_dow
from amlgnn.sequences import BIG, ROLE_RECEIVER, ROLE_SENDER, EventIndex

UNIT_S = 60  # seconds per SANITISED time-key unit
N_AMOUNT_BINS = 32
N_DT_BINS = 16  # 0 = no earlier event, 1 = gap of zero, 2..15 = log10(seconds) bins
HEADS = ("role", "amount_bin", "fmt", "cp_type", "cp_new", "dt_bin")
HEADS_NOTYPE = tuple(h for h in HEADS if h != "cp_type")
COLS = ("role", "amount_bin", "fmt", "cp_type", "cp_new", "dt_bin", "hour_bin", "dow")
COL = {c: i for i, c in enumerate(COLS)}
L_CONTEXT = 32


# --------------------------------------------------------------------------- tokenisation


@dataclass
class Edges:
    """Train-fitted bin edges."""

    amount: np.ndarray  # 31 interior edges over log1p(amount)
    dt: np.ndarray  # 13 interior edges over log10(seconds) for gaps > 0

    def to_json(self) -> dict:
        return {"amount": self.amount.tolist(), "dt": self.dt.tolist()}

    @classmethod
    def from_json(cls, d: dict) -> Edges:
        return cls(np.asarray(d["amount"]), np.asarray(d["dt"]))


@dataclass
class Tokens:
    """Integer fields per flat event (aligned with the ``EventIndex`` arrays)."""

    inp: np.ndarray  # (E, 8) uint8, as context input (dt_bin = dt_in)
    tgt: np.ndarray  # (E, 8) uint8, as target (dt_bin = dt_tgt)
    group: np.ndarray  # (E,) int64 account of each event
    split: np.ndarray  # (E,) uint8 0/1/2 train/val/test of the event's transaction
    edges: Edges
    cohort: np.ndarray | None = field(default=None)  # (n_groups,) cohort code per account


def log_amount(tx: pd.DataFrame) -> np.ndarray:
    return np.log1p(tx["amount"].to_numpy(np.float64))


def fit_edges(tx: pd.DataFrame, ev: EventIndex) -> Edges:
    """Quantile edges on the train split: amount bins over train transactions, dt bins over train events."""
    tr = (tx["split"].astype(str) == "train").to_numpy()
    la = log_amount(tx)[tr]
    amount = np.unique(np.quantile(la, np.linspace(0, 1, N_AMOUNT_BINS + 1)[1:-1]))
    gap = _gap_prev(ev)
    row_train = tr[ev.row_id]
    g = gap[row_train & (gap > 0)]
    dt = np.quantile(np.log10(g * UNIT_S), np.linspace(0, 1, N_DT_BINS - 1)[1:-1])
    return Edges(amount, dt)


def _gap_prev(ev: EventIndex) -> np.ndarray:
    """Gap (time-key units) to the previous stored event of the account; -1 for the first event."""
    g = np.repeat(np.arange(ev.n_groups), np.diff(ev.indptr))
    tk = ev.time_key
    gap = np.full(len(tk), -1, dtype=np.int64)
    same = np.zeros(len(tk), dtype=bool)
    same[1:] = g[1:] == g[:-1]
    gap[1:][same[1:]] = (tk[1:] - tk[:-1])[same[1:]]
    return gap


def _dt_bin(gap: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """-1 -> 0 (no earlier event); 0 -> 1; otherwise 2 + log10-seconds bin."""
    out = np.zeros(len(gap), dtype=np.int64)
    pos = gap > 0
    out[gap == 0] = 1
    out[pos] = 2 + np.searchsorted(edges, np.log10(gap[pos] * UNIT_S), side="right")
    return np.minimum(out, N_DT_BINS - 1)


def tokenise(tx: pd.DataFrame, ev: EventIndex, is_merchant: np.ndarray | None, edges: Edges | None = None,
             view: str = "SANITISED") -> Tokens:
    """Per-event integer fields. ``is_merchant`` is ``None`` for datasets without profiles (cp_type = 0)."""
    if view != "SANITISED":
        raise ValueError("behaviour-model tokenisation is defined on the SANITISED view only")
    edges = edges or fit_edges(tx, ev)
    E = len(ev.row_id)
    g = np.repeat(np.arange(ev.n_groups, dtype=np.int64), np.diff(ev.indptr))
    tk = ev.time_key.astype(np.int64)
    row = ev.row_id.astype(np.int64)

    amount_bin = np.searchsorted(edges.amount, log_amount(tx), side="right")[row]
    fmt = tx["fmt"].cat.codes.to_numpy(np.int64)[row]
    cp = ev.counterparty.astype(np.int64)
    cp_type = is_merchant[cp].astype(np.int64) if is_merchant is not None else np.zeros(E, np.int64)

    # cp_new: no earlier event (strictly smaller time key) of the account with this counterparty
    code = g * (int(cp.max()) + 1) + cp
    order = np.lexsort((tk, code))
    code_s, tk_s = code[order], tk[order]
    start = np.ones(E, dtype=bool)
    start[1:] = code_s[1:] != code_s[:-1]
    first_tk = tk_s[np.flatnonzero(start)][np.cumsum(start) - 1]
    cp_new = np.zeros(E, dtype=np.int64)
    cp_new[order] = (tk_s == first_tk).astype(np.int64)

    dt_in = _dt_bin(_gap_prev(ev), edges.dt)
    # target gap: last event of the same account with a strictly smaller time key
    idx = np.searchsorted(ev.keys, g * BIG + tk, side="left") - 1
    has = idx >= ev.indptr[g]
    gap_t = np.where(has, tk - tk[np.maximum(idx, 0)], -1)
    dt_tgt = _dt_bin(gap_t, edges.dt)

    hour_bin = ((tk // 60) % 24) // 3
    dow = (tk // 1440 + _start_dow(tx)) % 7

    def stack(dt: np.ndarray) -> np.ndarray:
        return np.stack([ev.role.astype(np.int64), amount_bin, fmt, cp_type, cp_new, dt, hour_bin, dow], 1).astype(np.uint8)

    split = tx["split"].astype(str).map({"train": 0, "val": 1, "test": 2}).to_numpy(np.uint8)[row]
    return Tokens(stack(dt_in), stack(dt_tgt), g, split, edges)


# --------------------------------------------------------------------------- batches


def gather_batch(ev: EventIndex, tok: Tokens, pos_target: np.ndarray, k: int = L_CONTEXT) -> dict[str, np.ndarray]:
    """Context (last ``k`` events strictly before each target), right-aligned, plus the target fields."""
    g = tok.group[pos_target]
    tk = ev.time_key[pos_target]
    pos, n = ev.last_k(g, tk, k)
    valid = pos >= 0
    ctx = tok.inp[np.where(valid, pos, 0)]
    return {"ctx": ctx, "valid": valid, "n": n, "tgt": tok.tgt[pos_target], "group": g}


def to_torch(b: dict[str, np.ndarray], device: str) -> dict[str, torch.Tensor]:
    return {
        "ctx": torch.from_numpy(b["ctx"].astype(np.int64)).to(device),
        "valid": torch.from_numpy(b["valid"]).to(device),
        "n": torch.from_numpy(b["n"]).to(device),
        "tgt": torch.from_numpy(b["tgt"].astype(np.int64)).to(device),
        "group": torch.from_numpy(b["group"]).to(device),
    }


# --------------------------------------------------------------------------- model

IN_VOCAB = {"role": 2, "amount_bin": N_AMOUNT_BINS, "fmt": 4, "cp_type": 2, "cp_new": 2, "dt_bin": N_DT_BINS,
            "hour_bin": 8, "dow": 7}


class BehaviourTransformer(nn.Module):
    """Profile token + causal transformer over an account's recent events -> next-event logits.

    ``profile`` has shape ``(n_accounts, P)``; ``None`` (the no-type model) uses a learned start token and
    drops the ``cp_type`` field from inputs and heads.
    """

    def __init__(self, profile: np.ndarray | None, n_fmt: int = 4, d: int = 64, L: int = L_CONTEXT,
                 heads: int = 4, ff: int = 128, layers: int = 2, dropout: float = 0.1, with_type: bool = True):
        super().__init__()
        self.L, self.d, self.with_type = L, d, with_type
        self.in_fields = tuple(c for c in COLS if with_type or c != "cp_type")
        self.heads = HEADS if with_type else HEADS_NOTYPE
        vocab = dict(IN_VOCAB, fmt=n_fmt)
        self.vocab = vocab
        self.emb = nn.ModuleDict({c: nn.Embedding(vocab[c], d) for c in self.in_fields})
        self.pos = nn.Embedding(L, d)  # recency rank: 0 = most recent
        if profile is not None:
            self.register_buffer("profile", torch.as_tensor(profile, dtype=torch.float32), persistent=False)
            self.profile_mlp = nn.Sequential(nn.Linear(profile.shape[1], d), nn.GELU(), nn.Linear(d, d))
        else:
            self.profile = None
            self.start = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.hour_t = nn.Embedding(vocab["hour_bin"], 16)
        self.dow_t = nn.Embedding(vocab["dow"], 16)
        # The gap head sees the state only: with the target's hour and weekday it could read the gap
        # off the clock (the context carries the previous events' hour and weekday).
        self.out = nn.ModuleDict({h: nn.Sequential(nn.Linear(d + (0 if h == "dt_bin" else 32), d), nn.GELU(),
                                                   nn.Linear(d, vocab[h])) for h in self.heads})
        self.register_buffer("causal", torch.triu(torch.ones(L + 1, L + 1, dtype=torch.bool), 1), persistent=False)
        self.register_buffer("rank", torch.arange(L - 1, -1, -1), persistent=False)

    def forward(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ctx, valid, n, tgt = b["ctx"], b["valid"], b["n"], b["tgt"]
        B = ctx.shape[0]
        x = self.pos(self.rank)[None].expand(B, -1, -1)
        for c in self.in_fields:
            x = x + self.emb[c](ctx[..., COL[c]])
        x = x * valid[..., None]
        if self.profile is not None:
            first = self.profile_mlp(self.profile[b["group"]])
        else:
            first = self.start[None].expand(B, -1)
        seq = torch.cat([first[:, None], x], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=ctx.device), ~valid], 1)
        h = self.enc(seq, mask=self.causal, src_key_padding_mask=pad)
        state = h[torch.arange(B, device=ctx.device), torch.where(n > 0, self.L, 0)]
        z = torch.cat([state, self.hour_t(tgt[:, COL["hour_bin"]]), self.dow_t(tgt[:, COL["dow"]])], 1)
        return state, {hd: self.out[hd](state if hd == "dt_bin" else z) for hd in self.heads}


def head_nll(logits: dict[str, torch.Tensor], tgt: torch.Tensor) -> torch.Tensor:
    """(B, H) negative log-likelihood of the target fields."""
    return torch.stack([F.cross_entropy(lg, tgt[:, COL[h]], reduction="none") for h, lg in logits.items()], 1)


# --------------------------------------------------------------------------- training


def make_model(profile: np.ndarray | None, with_type: bool, n_fmt: int, **kw) -> BehaviourTransformer:
    return BehaviourTransformer(profile if with_type else None, n_fmt=n_fmt, with_type=with_type, **kw)


@torch.no_grad()
def eval_loss(model: BehaviourTransformer, ev: EventIndex, tok: Tokens, pos: np.ndarray, device: str,
              batch: int = 4096) -> np.ndarray:
    """Mean per-head NLL over target events ``pos``."""
    model.eval()
    tot = np.zeros(len(model.heads))
    for i in range(0, len(pos), batch):
        b = to_torch(gather_batch(ev, tok, pos[i:i + batch]), device)
        _, lg = model(b)
        tot += head_nll(lg, b["tgt"]).sum(0).cpu().numpy()
    return tot / max(len(pos), 1)


def train(model: BehaviourTransformer, ev: EventIndex, tok: Tokens, *, device: str, seed: int,
          epochs: int = 5, samples_per_epoch: int = 2_000_000, batch: int = 1024, lr: float = 3e-4,
          n_eval: int = 200_000, log: list | None = None) -> dict:
    """Label-free next-event training; keeps the weights of the epoch with the lowest val-period loss."""
    rng = np.random.default_rng(seed)
    train_pos = np.flatnonzero(tok.split == 0)
    val_pos = np.flatnonzero(tok.split == 1)
    val_fix = np.sort(rng.choice(val_pos, min(n_eval, len(val_pos)), replace=False))
    tr_fix = np.sort(rng.choice(train_pos, min(n_eval, len(train_pos)), replace=False))
    per_epoch = min(samples_per_epoch, len(train_pos))
    steps_per_epoch = max(per_epoch // batch, 1)
    total = steps_per_epoch * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s / total, 1.0))))
    model.to(device)
    best, best_state, best_epoch, t0 = float("inf"), None, -1, time.time()
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(train_pos)[: steps_per_epoch * batch]
        run = 0.0
        for s in range(steps_per_epoch):
            b = to_torch(gather_batch(ev, tok, order[s * batch:(s + 1) * batch]), device)
            _, lg = model(b)
            loss = head_nll(lg, b["tgt"]).mean(0).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss.detach())
        v = eval_loss(model, ev, tok, val_fix, device)
        t = eval_loss(model, ev, tok, tr_fix, device)
        row = {"epoch": epoch, "train_running": run / steps_per_epoch, "train_eval": float(t.sum()),
               "val": float(v.sum()), "seconds": time.time() - t0, **{f"val_{h}": float(x) for h, x in zip(model.heads, v)}}
        if log is not None:
            log.append(row)
        print(f"   epoch {epoch}: train {row['train_eval']:.4f}  val {row['val']:.4f}  ({row['seconds']:.0f}s)", flush=True)
        if row["val"] < best:
            best, best_epoch = row["val"], epoch
            best_state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "best_val": best}


# --------------------------------------------------------------------------- inference cache


@torch.no_grad()
def infer(model: BehaviourTransformer, ev: EventIndex, tok: Tokens, n_tx: int, device: str, batch: int = 8192,
          out: dict[str, np.ndarray] | None = None, positions: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-transaction, per-endpoint caches.

    Returns arrays ``state_src/state_dst`` (N, d) float16, ``nll_src/nll_dst`` (N, H) float32 (raw, not
    yet standardised) and ``hist`` (N, 2) int16. ``out`` may supply preallocated (memmap) arrays.
    ``positions`` (optional, used by the stress test) restricts inference to those flat event positions; other rows of ``out`` are left
    untouched.
    """
    model.eval().to(device)
    H, d = len(model.heads), model.d
    if out is None:
        out = {"state_src": np.zeros((n_tx, d), np.float16), "state_dst": np.zeros((n_tx, d), np.float16),
               "nll_src": np.zeros((n_tx, H), np.float32), "nll_dst": np.zeros((n_tx, H), np.float32),
               "hist": np.zeros((n_tx, 2), np.int16)}
    all_pos = np.arange(len(ev.row_id)) if positions is None else np.asarray(positions)
    for i in range(0, len(all_pos), batch):
        pos = all_pos[i:i + batch]
        raw = gather_batch(ev, tok, pos)
        b = to_torch(raw, device)
        state, lg = model(b)
        nll = head_nll(lg, b["tgt"]).cpu().numpy().astype(np.float32)
        state = state.cpu().numpy().astype(np.float16)
        row, role = ev.row_id[pos], ev.role[pos]
        for r, name in ((ROLE_SENDER, "src"), (ROLE_RECEIVER, "dst")):
            m = role == r
            out[f"state_{name}"][row[m]] = state[m]
            out[f"nll_{name}"][row[m]] = nll[m]
            out["hist"][row[m], r] = np.minimum(raw["n"][m], L_CONTEXT)
    return out


# --------------------------------------------------------------------------- frequency baselines


def frequency_nll(tok: Tokens, heads: tuple[str, ...], groups: np.ndarray | None, n_groups: int, alpha: float = 1.0) -> np.ndarray:
    """(E, H) negative log frequency of each target field, fitted on train-split events.

    ``groups`` gives a cohort code per event (``None`` = one global cohort, the unconditional baseline).
    Counts use Laplace smoothing ``alpha``.
    """
    E = len(tok.split)
    grp = np.zeros(E, np.int64) if groups is None else groups
    G = 1 if groups is None else n_groups
    tr = tok.split == 0
    out = np.zeros((E, len(heads)), np.float64)
    for j, h in enumerate(heads):
        v = tok.tgt[:, COL[h]].astype(np.int64)
        V = IN_VOCAB[h] if h != "fmt" else max(IN_VOCAB[h], int(v.max()) + 1)  # fmt vocabulary is dataset-specific
        cnt = np.bincount(grp[tr] * V + v[tr], minlength=G * V).reshape(G, V).astype(np.float64)
        p = (cnt + alpha) / (cnt.sum(1, keepdims=True) + alpha * V)
        out[:, j] = -np.log(p[grp, v])
    return out.astype(np.float32)


def scatter_endpoints(ev: EventIndex, per_event: np.ndarray, n_tx: int) -> tuple[np.ndarray, np.ndarray]:
    """Map a per-event array to per-transaction (sender, receiver) arrays."""
    src = np.zeros((n_tx, per_event.shape[1]), per_event.dtype)
    dst = np.zeros_like(src)
    s, r = ev.role == ROLE_SENDER, ev.role == ROLE_RECEIVER
    src[ev.row_id[s]] = per_event[s]
    dst[ev.row_id[r]] = per_event[r]
    return src, dst
