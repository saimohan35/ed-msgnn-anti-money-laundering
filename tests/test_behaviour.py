"""Behaviour model: tokenisation, strict context, causality of the cache, label independence, training smoke."""

import numpy as np
import pandas as pd
import pytest
import torch

from amlgnn.models import behaviour as bh
from amlgnn.sequences import AccountEvents
from test_features import synth


@pytest.fixture(scope="module")
def setup():
    tx, acc = synth(n=1500, n_acc=25)
    ev = AccountEvents.build(tx, "SANITISED", n_acc=25)
    is_m = acc["is_merchant"].to_numpy()
    edges = bh.fit_edges(tx, ev)
    return tx, acc, ev, is_m, edges


def tiny_model(acc_n=25, with_type=True):
    torch.manual_seed(0)
    prof = np.random.default_rng(0).normal(size=(acc_n, 5)).astype(np.float32)
    return bh.make_model(prof, with_type, 3, d=16, heads=2, ff=32, layers=1, dropout=0.0)


def cache(tx, ev, is_m, edges, model):
    tok = bh.tokenise(tx, ev, is_m, edges)
    return bh.infer(model, ev, tok, len(tx), "cpu", batch=300), tok


def test_token_ranges(setup):
    tx, acc, ev, is_m, edges = setup
    tok = bh.tokenise(tx, ev, is_m, edges)
    n_fmt = len(tx["fmt"].cat.categories)
    for c, i in bh.COL.items():
        size = n_fmt if c == "fmt" else bh.IN_VOCAB[c]
        assert tok.inp[:, i].max() < size and tok.tgt[:, i].max() < size, c
    assert len(edges.amount) <= bh.N_AMOUNT_BINS - 1 and len(edges.dt) == bh.N_DT_BINS - 3


def test_cp_new_and_gaps_hand_checked():
    # account 0 events: (t=10, cp1) (t=10, cp1) (t=70, cp1) (t=70, cp2) ; one train split
    n = 4
    tx = pd.DataFrame({"row_id": np.arange(n, dtype=np.int32), "ts_min": np.array([10, 10, 70, 70], np.int32),
                       "src": np.zeros(n, np.int32), "dst": np.array([1, 1, 1, 2], np.int32),
                       "amount": [5.0, 5.0, 5.0, 5.0], "fmt": pd.Categorical(["Card"] * n),
                       "split": pd.Categorical(["train"] * n, categories=["train", "val", "test"]),
                       "pair_id": np.array([0, 0, 0, 1], np.int32),
                       "ts": pd.Timestamp("2025-01-01") + pd.to_timedelta([600, 600, 4200, 4200], unit="s")})
    ev = AccountEvents.build(tx, "SANITISED", n_acc=3)
    tok = bh.tokenise(tx, ev, None, bh.Edges(np.array([1.0]), np.linspace(1, 4, 14)))
    a0 = slice(ev.indptr[0], ev.indptr[1])
    cp_new = tok.inp[a0, bh.COL["cp_new"]]
    # first two events share minute 10 with cp1: both new; later cp1 event not new; cp2 is new
    assert sorted(cp_new.tolist()) == [0, 1, 1, 1]
    assert cp_new[tok.inp[a0, bh.COL["cp_new"]] == 0].size == 1
    dt_in = tok.inp[a0, bh.COL["dt_bin"]]
    dt_tg = tok.tgt[a0, bh.COL["dt_bin"]]
    assert dt_in[0] == 0 and dt_in[1] == 1          # first event; same-minute gap of zero
    assert dt_tg[0] == 0 and dt_tg[1] == 0          # targets in minute 10 see no earlier event
    assert dt_tg[2] >= 2 and dt_tg[3] >= 2 and dt_tg[2] == dt_tg[3]  # both look back to minute 10, gap 60 min


def test_context_is_strictly_earlier(setup):
    tx, acc, ev, is_m, edges = setup
    tok = bh.tokenise(tx, ev, is_m, edges)
    pos = np.arange(0, len(ev.row_id), 7)
    g = tok.group[pos]
    p, n = ev.last_k(g, ev.time_key[pos], bh.L_CONTEXT)
    for i in range(len(pos)):
        used = p[i][p[i] >= 0]
        assert (ev.time_key[used] < ev.time_key[pos[i]]).all()
        assert (tok.group[used] == g[i]).all()


@pytest.mark.parametrize("with_type", [True, False])
def test_cache_causal_future_independence(setup, with_type):
    tx, acc, ev, is_m, edges = setup
    model = tiny_model(with_type=with_type)
    base, _ = cache(tx, ev, is_m, edges, model)
    rng = np.random.default_rng(3)
    for r0 in (400, 900, 1300):
        t0 = int(tx["ts_min"].iloc[r0])
        alt = tx.copy()
        # change this transaction and everything after it: amounts, formats, counterparties
        later = np.flatnonzero(alt["ts_min"].to_numpy() >= t0)
        alt.loc[later, "amount"] = rng.uniform(1, 1e5, len(later))
        alt.loc[later, "fmt"] = pd.Categorical(rng.choice(["Card", "Cash", "Mobile"], len(later)),
                                               categories=tx["fmt"].cat.categories)
        alt.loc[later, "dst"] = rng.integers(0, 25, len(later)).astype(np.int32)
        ev2 = AccountEvents.build(alt, "SANITISED", n_acc=25)
        new, _ = cache(alt, ev2, is_m, edges, model)
        keep = np.flatnonzero(tx["ts_min"].to_numpy() < t0)
        # rows strictly before t0 are unchanged for sender view; receiver view too unless the receiver itself changed
        # (dst of earlier rows is untouched, so every earlier row is fully unchanged)
        for k in ("state_src", "state_dst", "nll_src", "nll_dst", "hist"):
            np.testing.assert_allclose(new[k][keep].astype(np.float64), base[k][keep].astype(np.float64), atol=1e-6)


def test_same_minute_events_invisible(setup):
    tx, acc, ev, is_m, edges = setup
    model = tiny_model()
    base, _ = cache(tx, ev, is_m, edges, model)
    # rows of one minute: modify one transaction's amount; the other same-minute rows must not move
    m = tx["ts_min"].to_numpy()
    minute = pd.Series(m).value_counts().index[0]
    rows = np.flatnonzero(m == minute)
    assert len(rows) >= 2
    alt = tx.copy()
    alt.loc[rows[0], "amount"] = 12345.0
    ev2 = AccountEvents.build(alt, "SANITISED", n_acc=25)
    new, _ = cache(alt, ev2, is_m, edges, model)
    others = rows[1:]
    # sender-side caches of other rows share no *context* change (target fields differ only for the edited row)
    assert np.allclose(new["state_src"][others].astype(float), base["state_src"][others].astype(float), atol=1e-6)
    assert np.allclose(new["state_dst"][others].astype(float), base["state_dst"][others].astype(float), atol=1e-6)


def test_label_independence(setup):
    tx, acc, ev, is_m, edges = setup
    model = tiny_model()
    base, _ = cache(tx, ev, is_m, edges, model)
    shuf = tx.drop(columns=["y", "injected", "comp_id", "typology"])
    new, _ = cache(shuf, ev, is_m, edges, model)
    for k in base:
        np.testing.assert_array_equal(base[k], new[k])


def test_cache_complete_and_finite(setup):
    tx, acc, ev, is_m, edges = setup
    out, _ = cache(tx, ev, is_m, edges, tiny_model())
    for k, v in out.items():
        assert np.isfinite(v.astype(np.float64)).all(), k
    assert (np.abs(out["state_src"].astype(float)).sum(1) > 0).all()
    assert out["hist"].max() <= bh.L_CONTEXT and out["hist"].min() >= 0
    assert out["nll_src"].shape == (len(tx), 6) and out["state_dst"].shape == (len(tx), 16)


def test_no_type_model_has_five_heads(setup):
    tx, acc, ev, is_m, edges = setup
    out, _ = cache(tx, ev, is_m, edges, tiny_model(with_type=False))
    assert out["nll_src"].shape[1] == 5


def test_training_reduces_loss(setup):
    tx, acc, ev, is_m, edges = setup
    tok = bh.tokenise(tx, ev, is_m, edges)
    model = tiny_model()
    log: list = []
    res = bh.train(model, ev, tok, device="cpu", seed=0, epochs=4, samples_per_epoch=1800, batch=128, lr=3e-3, n_eval=500, log=log)
    assert log[-1]["train_running"] < log[0]["train_running"]
    assert res["best_val"] <= log[0]["val"] + 1e-9


def test_frequency_baseline_uses_train_only(setup):
    tx, acc, ev, is_m, edges = setup
    tok = bh.tokenise(tx, ev, is_m, edges)
    a = bh.frequency_nll(tok, bh.HEADS, None, 1)
    alt = tok.tgt.copy()
    alt[tok.split != 0] = 0  # destroy non-train targets
    from dataclasses import replace
    b = bh.frequency_nll(replace(tok, tgt=alt), bh.HEADS, None, 1)
    np.testing.assert_allclose(a[tok.split == 0], b[tok.split == 0])


def test_module_does_not_touch_labels():
    import inspect
    src = inspect.getsource(bh)
    for word in ('["y"]', "injected", "comp_id", "typology"):
        assert word not in src.replace("``y`` nor ``injected``", "")
