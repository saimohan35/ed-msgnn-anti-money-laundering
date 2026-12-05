"""Deterministic temporal neighbourhood sampler.

For a batch of seed transactions, hop 1 takes, for each seed endpoint, the most
recent ``f_in`` incoming and ``f_out`` outgoing transactions with time key
strictly before the seed's; hop 2 does the same for newly reached accounts,
still bounded by the seed's time key. Each seed gets its own disjoint
subgraph (nodes duplicated across seeds), so nothing crosses seeds and the time
bound is exact. The seed itself can never appear (same key is invisible).

Edges of a seed are unique transactions (an edge found from both of its
endpoints, or at both hops, is kept once). Accounts already expanded at an
earlier hop (the seed endpoints) are not expanded again.

Neither ``y`` nor ``injected`` is read here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from amlgnn.features import time_key
from amlgnn.sequences import ROLE_RECEIVER, ROLE_SENDER, AccountEvents, EventIndex


@dataclass
class Batch:
    node_acc: np.ndarray      # (V,) global account id of each local node
    node_seed: np.ndarray     # (V,) which seed the node belongs to
    edge_index: np.ndarray    # (2, E) local ids, direction src -> dst
    edge_row: np.ndarray      # (E,) global row_id
    edge_seed: np.ndarray     # (E,) seed index in [0, B)
    edge_dt: np.ndarray       # (E,) seed time - edge time, seconds
    seed_src: np.ndarray      # (B,) local node id
    seed_dst: np.ndarray      # (B,)
    seed_row: np.ndarray      # (B,) global row_id
    tensors: dict = field(default_factory=dict)  # filled by collate


class TemporalNeighbourSampler:
    def __init__(self, tx: pd.DataFrame, events: AccountEvents | None = None,
                 fanouts: list[tuple[int, int]] | None = None, view: str = "SANITISED"):
        self.fanouts = fanouts if fanouts is not None else [(10, 10), (5, 5)]
        self.src = tx["src"].to_numpy(np.int64)
        self.dst = tx["dst"].to_numpy(np.int64)
        self.tk, self.unit = time_key(tx, view)
        ev = events if events is not None else AccountEvents.build(tx, view)
        self.n_acc = ev.n_groups
        self.by_role = {ROLE_SENDER: EventIndex.restrict(ev, ROLE_SENDER),
                        ROLE_RECEIVER: EventIndex.restrict(ev, ROLE_RECEIVER)}

    def _expand(self, seed_ix: np.ndarray, acc: np.ndarray, seed_tk: np.ndarray,
                f_in: int, f_out: int) -> tuple[np.ndarray, np.ndarray]:
        """Edges (seed index, row_id) for frontier pairs (seed_ix, acc)."""
        out_s, out_r = [], []
        for role, f in ((ROLE_RECEIVER, f_in), (ROLE_SENDER, f_out)):
            if f == 0 or len(acc) == 0:
                continue
            ev = self.by_role[role]
            pos, _ = ev.last_k(acc, seed_tk[seed_ix], f)
            valid = pos >= 0
            out_s.append(np.broadcast_to(seed_ix[:, None], pos.shape)[valid])
            out_r.append(ev.row_id[pos[valid]].astype(np.int64))
        if not out_s:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        return np.concatenate(out_s), np.concatenate(out_r)

    def sample(self, seed_rows: np.ndarray) -> Batch:
        seed_rows = np.asarray(seed_rows, dtype=np.int64)
        b = len(seed_rows)
        n_tx = len(self.src)
        s_src, s_dst, s_tk = self.src[seed_rows], self.dst[seed_rows], self.tk[seed_rows]
        seed_tk = s_tk  # indexed by seed index

        # frontier = unique (seed, account) pairs, encoded as seed * n_acc + acc
        expanded = np.unique(np.concatenate([np.arange(b) * self.n_acc + s_src, np.arange(b) * self.n_acc + s_dst]))
        frontier = expanded
        edge_keys = []  # seed * n_tx + row
        for f_in, f_out in self.fanouts:
            if len(frontier) == 0:
                break
            fs, fa = frontier // self.n_acc, frontier % self.n_acc
            es, er = self._expand(fs, fa, seed_tk, f_in, f_out)
            edge_keys.append(es * n_tx + er)
            # newly reached accounts
            ends = np.concatenate([es * self.n_acc + self.src[er], es * self.n_acc + self.dst[er]])
            frontier = np.setdiff1d(np.unique(ends), expanded, assume_unique=True)
            expanded = np.union1d(expanded, frontier)

        keys = np.unique(np.concatenate(edge_keys)) if edge_keys else np.empty(0, np.int64)
        e_seed, e_row = keys // n_tx, keys % n_tx
        e_src, e_dst = self.src[e_row], self.dst[e_row]

        # local node ids: unique (seed, acc) over edge endpoints and seed endpoints
        all_nodes = np.concatenate([e_seed * self.n_acc + e_src, e_seed * self.n_acc + e_dst,
                                    np.arange(b) * self.n_acc + s_src, np.arange(b) * self.n_acc + s_dst])
        uniq, inv = np.unique(all_nodes, return_inverse=True)
        ne = len(e_row)
        return Batch(
            node_acc=(uniq % self.n_acc).astype(np.int64),
            node_seed=(uniq // self.n_acc).astype(np.int64),
            edge_index=np.stack([inv[:ne], inv[ne:2 * ne]]).astype(np.int64),
            edge_row=e_row,
            edge_seed=e_seed,
            edge_dt=((seed_tk[e_seed] - self.tk[e_row]) * self.unit).astype(np.int64),
            seed_src=inv[2 * ne:2 * ne + b].astype(np.int64),
            seed_dst=inv[2 * ne + b:].astype(np.int64),
            seed_row=seed_rows,
        )


@dataclass
class Lookups:
    """Optional per-row / per-account arrays attached by ``collate`` (all indexed by global id)."""

    edge_feat: np.ndarray | None = None       # (N, F) per-transaction features, e.g. T group
    profile: np.ndarray | None = None         # (n_acc, P) P(acc)
    beh_state_src: np.ndarray | None = None   # (N, 64) behaviour-model caches
    beh_state_dst: np.ndarray | None = None
    beh_surp_src: np.ndarray | None = None    # (N, 6)
    beh_surp_dst: np.ndarray | None = None
    text_emb: np.ndarray | None = None        # (n_acc, D) account text embeddings


def collate(batch: Batch, lookups: Lookups):
    """Attach torch tensors looked up by ``edge_row`` / ``node_acc`` / ``seed_row``."""
    import torch

    def t(a: np.ndarray) -> "torch.Tensor":
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32 if a.dtype.kind == "f" else a.dtype))

    out: dict = {}
    r, s = batch.edge_row, batch.seed_row
    if lookups.edge_feat is not None:
        out["edge_x"] = t(lookups.edge_feat[r])
        out["seed_x"] = t(lookups.edge_feat[s])
    if lookups.profile is not None:
        out["node_p"] = t(lookups.profile[batch.node_acc])
    if lookups.beh_surp_src is not None and lookups.beh_surp_dst is not None:
        out["edge_surp"] = t(np.concatenate([lookups.beh_surp_src[r], lookups.beh_surp_dst[r]], axis=1))
        out["seed_surp"] = t(np.concatenate([lookups.beh_surp_src[s], lookups.beh_surp_dst[s]], axis=1))
    if lookups.beh_state_src is not None and lookups.beh_state_dst is not None:
        out["seed_state_src"] = t(np.asarray(lookups.beh_state_src[s]).astype(np.float32))
        out["seed_state_dst"] = t(np.asarray(lookups.beh_state_dst[s]).astype(np.float32))
    if lookups.text_emb is not None:
        out["node_text"] = t(lookups.text_emb[batch.node_acc])
    out["edge_index"] = torch.from_numpy(batch.edge_index)
    out["edge_dt"] = torch.from_numpy(batch.edge_dt.astype(np.float32))
    out["edge_seed"] = torch.from_numpy(batch.edge_seed)
    out["seed_src"] = torch.from_numpy(batch.seed_src)
    out["seed_dst"] = torch.from_numpy(batch.seed_dst)
    batch.tensors = out
    return batch


def load_lookups(dataset: str = "transxion", view: str = "SANITISED", groups: tuple[str, ...] = ("T",)) -> Lookups:
    """Load edge features (columns whose prefix is in ``groups``) and profile vectors from artifacts."""
    from amlgnn.data import artifacts_dir

    d = artifacts_dir(dataset)
    feat = pd.read_parquet(d / f"feat_{view}.parquet")
    cols = [c for c in feat.columns if c.split("_", 1)[0] in groups]
    return Lookups(edge_feat=feat[cols].to_numpy(np.float32), profile=np.load(d / "profile.npy"))
