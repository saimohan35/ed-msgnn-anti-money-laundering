"""Sequences and temporal sampler vs brute force, causality, fan-out, throughput."""

import time

import numpy as np
import pandas as pd
import pytest

from amlgnn import data
from amlgnn.sampler import Lookups, TemporalNeighbourSampler, collate
from amlgnn.sequences import AccountEvents, PairEvents, tie_key
from test_features import synth

FANOUTS = [(4, 3), (2, 2)]


def latest(cand: np.ndarray, tk: np.ndarray, k: int, view: str = "SANITISED") -> np.ndarray:
    """The k most recent rows of ``cand`` by (time key, view tie key)."""
    cand = np.asarray(cand)
    return cand[np.lexsort((tie_key(cand, view), tk[cand]))][-k:]


def brute(tx: pd.DataFrame, seed: int, fanouts, tk: np.ndarray, view: str = "SANITISED") -> set[int]:
    src, dst = tx["src"].to_numpy(), tx["dst"].to_numpy()
    t0 = tk[seed]
    earlier = tk < t0

    def expand(acc: int, f_in: int, f_out: int) -> set[int]:
        inc = latest(np.flatnonzero(earlier & (dst == acc)), tk, f_in, view) if f_in else []
        out = latest(np.flatnonzero(earlier & (src == acc)), tk, f_out, view) if f_out else []
        return set(map(int, inc)) | set(map(int, out))

    done = {int(src[seed]), int(dst[seed])}
    frontier, edges = set(done), set()
    for f_in, f_out in fanouts:
        new_edges = set()
        for a in sorted(frontier):
            new_edges |= expand(a, f_in, f_out)
        edges |= new_edges
        reached = {int(src[e]) for e in new_edges} | {int(dst[e]) for e in new_edges}
        frontier = reached - done
        done |= frontier
    return edges


def check(tx: pd.DataFrame, n_seeds: int, rng: np.random.Generator, view: str = "SANITISED") -> None:
    s = TemporalNeighbourSampler(tx, fanouts=FANOUTS, view=view)
    seeds = rng.choice(len(tx), n_seeds, replace=False)
    b = s.sample(seeds)
    tk = s.tk
    assert (tk[b.edge_row] < tk[seeds[b.edge_seed]]).all()  # strictly earlier
    assert (b.edge_row != seeds[b.edge_seed]).all()
    assert (b.edge_dt > 0).all()
    for i, seed in enumerate(seeds):
        got = set(map(int, b.edge_row[b.edge_seed == i]))
        assert got == brute(tx, int(seed), FANOUTS, tk, view)
        # seed endpoints map back to the seed's accounts
        assert b.node_acc[b.seed_src[i]] == tx["src"].iloc[seed]
        assert b.node_acc[b.seed_dst[i]] == tx["dst"].iloc[seed]
    # disjoint subgraphs: an edge's endpoints belong to its own seed
    assert (b.node_seed[b.edge_index[0]] == b.edge_seed).all()
    assert (b.node_seed[b.edge_index[1]] == b.edge_seed).all()
    # local edges carry the right accounts
    assert (b.node_acc[b.edge_index[0]] == tx["src"].to_numpy()[b.edge_row]).all()
    assert (b.node_acc[b.edge_index[1]] == tx["dst"].to_numpy()[b.edge_row]).all()
    # fan-out bound: hop 1 <= 2*(f_in+f_out), hop 2 <= 2*(f_in+f_out) * (f_in2+f_out2) frontier accounts
    cap = 2 * sum(FANOUTS[0]) + 2 * sum(FANOUTS[0]) * sum(FANOUTS[1])
    assert np.bincount(b.edge_seed, minlength=n_seeds).max() <= cap


def test_sampler_matches_brute_force_synthetic():
    tx, _ = synth(n=1200, n_acc=15)
    check(tx, 200, np.random.default_rng(0))
    check(tx, 100, np.random.default_rng(1), view="RAW")


def test_sanitised_order_within_a_minute_ignores_row_order():
    """row_id follows second-level order, so it must not order same-minute events in SANITISED."""
    tx, _ = synth(n=1200, n_acc=15)
    for ev in (AccountEvents.build(tx), PairEvents.build(tx)):
        g = np.repeat(np.arange(ev.n_groups), np.diff(ev.indptr))
        same = (g[1:] == g[:-1]) & (ev.time_key[1:] == ev.time_key[:-1]) & (ev.row_id[1:] != ev.row_id[:-1])
        assert same.sum() > 20  # the synthetic table is tie-heavy
        k = tie_key(ev.row_id, "SANITISED")
        assert (k[1:][same] > k[:-1][same]).all()
        up = (ev.row_id[1:][same] > ev.row_id[:-1][same]).mean()
        assert 0.2 < up < 0.8  # not file order
    raw = AccountEvents.build(tx, view="RAW")
    g = np.repeat(np.arange(raw.n_groups), np.diff(raw.indptr))
    same = (g[1:] == g[:-1]) & (raw.time_key[1:] == raw.time_key[:-1])
    assert (raw.row_id[1:][same] >= raw.row_id[:-1][same]).all()


def test_last_k_semantics_and_ties():
    tx, _ = synth(n=600, n_acc=8)
    ev = AccountEvents.build(tx)
    tk = tx["ts_min"].to_numpy()
    acc = np.arange(8)
    t = np.full(8, int(np.median(tk)))
    pos, n = ev.last_k(acc, t, 5)
    for a in acc:
        m = (tk < t[0])
        want = np.concatenate([np.flatnonzero(m & (tx["src"].to_numpy() == a)),
                               np.flatnonzero(m & (tx["dst"].to_numpy() == a))])
        want = latest(want, tk, 5)  # self-loops contribute two events with the same row
        got = ev.row_id[pos[a][pos[a] >= 0]]
        assert n[a] == len(want) and sorted(got) == sorted(want)
        assert (ev.time_key[pos[a][pos[a] >= 0]] < t[0]).all()
    pe = PairEvents.build(tx)
    p = tx["pair_id"].to_numpy()
    pid = np.array([p[100]])
    pos, n = pe.last_k_pair(pid, np.array([tk[100]]), 3)
    got = pe.row_id[pos[0][pos[0] >= 0]]
    want = latest(np.flatnonzero((p == p[100]) & (tk < tk[100])), tk, 3)
    assert sorted(got) == sorted(want)


def test_future_independence():
    tx, _ = synth(n=800, n_acc=12)
    seeds = np.arange(300, 340)
    a = TemporalNeighbourSampler(tx, fanouts=FANOUTS).sample(seeds)
    cut = tx.iloc[:340].reset_index(drop=True)
    b = TemporalNeighbourSampler(cut, fanouts=FANOUTS).sample(seeds)
    for x, y in ((a.edge_row, b.edge_row), (a.edge_dt, b.edge_dt), (a.edge_index, b.edge_index)):
        assert np.array_equal(x, y)


def test_collate_shapes():
    import torch

    tx, _ = synth(n=500, n_acc=10)
    s = TemporalNeighbourSampler(tx, fanouts=FANOUTS)
    b = collate(s.sample(np.arange(300, 332)), Lookups(
        edge_feat=np.random.rand(500, 4).astype(np.float32), profile=np.random.rand(10, 6).astype(np.float32)))
    e = len(b.edge_row)
    assert b.tensors["edge_x"].shape == (e, 4) and b.tensors["seed_x"].shape == (32, 4)
    assert b.tensors["node_p"].shape == (len(b.node_acc), 6)
    assert b.tensors["edge_index"].dtype == torch.int64


ARTIFACTS = data.artifacts_dir("transxion")
needs_artifacts = pytest.mark.skipif(not (ARTIFACTS / "tx.parquet").exists(), reason="artifacts missing")


@needs_artifacts
def test_real_data_500_seeds_and_throughput():
    tx = data.load_tx("transxion")
    s = TemporalNeighbourSampler(tx)  # default fanouts [(10,10),(5,5)]
    rng = np.random.default_rng(1)
    seeds = rng.choice(len(tx), 500, replace=False)
    b = s.sample(seeds)
    assert (s.tk[b.edge_row] < s.tk[seeds[b.edge_seed]]).all()
    assert (b.edge_row != seeds[b.edge_seed]).all()
    for i in range(0, 500, 25):  # brute force on a subset (full-table scans are slow)
        assert set(map(int, b.edge_row[b.edge_seed == i])) == brute(tx, int(seeds[i]), s.fanouts, s.tk)
    assert np.bincount(b.edge_seed, minlength=500).max() <= 2 * 20 + 40 * 10
    big = rng.choice(len(tx), 4096, replace=False)
    t0 = time.perf_counter()
    for i in range(0, 4096, 512):
        s.sample(big[i:i + 512])
    rate = 4096 / (time.perf_counter() - t0)
    print(f"sampling throughput: {rate:,.0f} seeds/s")
    assert rate >= 2000
