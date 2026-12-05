"""Neural baselines: epoch composition, loss, models (shape, finiteness, batch invariance, causality, label
independence), training smoke, prediction coverage."""

import numpy as np
import pandas as pd
import pytest
import torch

from amlgnn import inputs
from amlgnn.models import seqclf
from amlgnn.models.layers import TIME_DIM, TimeEncoding, focal_loss
from amlgnn.neural_runs import Context, build
from amlgnn.sequences import AccountEvents
from amlgnn.train import FitConfig, fit, predict, write_predictions
from test_features import synth

N_ACC = 25
MODELS = ["sage", "gat_edge", "multi_gin", "multi_pna", "multi_pna_tab", "tgat", "graph_tf", "seq_scratch"]


# --------------------------------------------------------------------------- epoch composition


def test_pair_mates_hand_checked():
    day = 1440
    pair = np.array([0, 0, 0, 0, 1, 1, 2])
    ts = np.array([0, 10 * day, 29 * day, 100 * day, 5 * day, 6 * day, 7 * day])
    y = np.array([1, 0, 0, 0, 0, 0, 0])
    got = inputs.pair_mates(pair, ts, y, np.arange(7))
    assert sorted(got) == [1, 2]  # same pair within 30 days; row 3 is 100 days away; pairs 1, 2 have no positive


def small_ctx(n=600, seed=0):
    tx, acc = synth(n=n, n_acc=N_ACC, seed=seed)
    rng = np.random.default_rng(seed)
    tx["y"] = (rng.random(n) < 0.04).astype(np.int8)
    y, split = tx["y"].to_numpy(np.int8), tx["split"].astype(str).to_numpy()
    ts_min = tx["ts_min"].to_numpy(np.int64)
    plan = inputs.TrainPlan.build(y, split, tx["pair_id"].to_numpy(), ts_min)
    vs = inputs.validation_subset("synthetic", y, split, tx["pair_id"].to_numpy(), ts_min, n_neg=50, cache=False)
    ev = AccountEvents.build(tx, "SANITISED", n_acc=N_ACC)
    prof = rng.normal(size=(N_ACC, 5)).astype(np.float32)
    feats = {g: rng.normal(size=(n, k)).astype(np.float32) for g, k in (("T", 6), ("TBRG", 14))}
    return Context("synthetic", "SANITISED", tx, acc, y, split, ev, prof, plan, vs,
                   {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}, feats)


def test_epoch_batches_keep_pairs_together_and_cover_positives():
    ctx = small_ctx()
    plan = ctx.plan
    batches = inputs.epoch_batches(plan, 0, 0, 32, n_neg=100)
    flat = np.concatenate(batches)
    assert len(flat) == len(set(flat))                     # no row twice
    assert set(plan.pos) <= set(flat) and set(plan.mates) <= set(flat)
    assert all(len(b) <= 32 for b in batches)
    where = {int(r): i for i, b in enumerate(batches) for r in b}
    for p in plan.pos:                                     # a positive and its pair-mates share a batch
        mates = plan.mates[plan.pair_id[plan.mates] == plan.pair_id[p]]
        group = np.concatenate([[p], mates, plan.pos[plan.pair_id[plan.pos] == plan.pair_id[p]]])
        if len(group) <= 32:
            assert len({where[int(r)] for r in group}) == 1
    assert inputs.epoch_batches(plan, 0, 0, 32, 100)[0].tolist() == batches[0].tolist()  # deterministic
    other = np.concatenate(inputs.epoch_batches(plan, 1, 0, 32, 100))
    assert set(other) != set(flat)                         # negatives are re-drawn every epoch


def test_validation_subset_contains_all_val_positives():
    ctx = small_ctx()
    val_pos = ctx.rows["val"][ctx.y[ctx.rows["val"]] == 1]
    assert set(val_pos) <= set(ctx.val_sub)
    assert (ctx.split[ctx.val_sub] == "val").all()


# --------------------------------------------------------------------------- layers


def test_focal_loss_hand_value():
    z = torch.tensor([0.0, 2.0])
    y = torch.tensor([1, 0])
    p0, p1 = 0.5, torch.sigmoid(torch.tensor(2.0)).item()
    want = (0.75 * (1 - p0) ** 2 * -np.log(p0) + 0.25 * (p1) ** 2 * -np.log(1 - p1)) / 2
    assert focal_loss(z, y).item() == pytest.approx(want, rel=1e-5)
    assert focal_loss(torch.tensor([5.0]), torch.tensor([1])).item() < 1e-4


def test_time_encoding_shape_range_and_off():
    dt = torch.tensor([0.0, 600.0, 86400.0])
    z = TimeEncoding()(dt)
    assert z.shape == (3, TIME_DIM) and z.abs().max() <= 1.0
    assert torch.allclose(z[0, 8:], torch.ones(8)) and torch.allclose(z[0, :8], torch.zeros(8))
    assert TimeEncoding(False)(dt).abs().sum() == 0
    assert not any(p.requires_grad for p in TimeEncoding().parameters())


# --------------------------------------------------------------------------- models


@pytest.fixture(scope="module")
def ctx():
    return small_ctx()


@pytest.fixture(scope="module", params=MODELS)
def built(request, ctx):
    torch.manual_seed(0)
    b = build(request.param, ctx)
    b.model.eval()
    return request.param, b


def test_forward_shape_and_finite(built, ctx):
    name, b = built
    rows = ctx.rows["val"][:40]
    z = b.model(b.make_batch(rows))
    assert z.shape == (40,) and torch.isfinite(z).all()


def test_batch_invariance_no_batch_statistics(built, ctx):
    """A seed's logit must not depend on the other seeds in the batch (no BatchNorm, disjoint subgraphs)."""
    name, b = built
    rows = ctx.rows["test"][:24]
    with torch.no_grad():
        full = b.model(b.make_batch(rows))
        for i in (0, 7, 23):
            alone = b.model(b.make_batch(rows[i:i + 1]))
            assert alone.item() == pytest.approx(full[i].item(), abs=2e-4), name


def test_batches_do_not_depend_on_labels(built, ctx):
    name, b = built
    rows = ctx.rows["val"][:30]
    ref = b.make_batch(rows)
    saved = ctx.tx[["y", "injected", "comp_id", "typology"]].copy()
    ctx.tx["y"] = np.random.default_rng(3).permutation(ctx.tx["y"].to_numpy())
    ctx.tx["injected"] = np.random.default_rng(4).permutation(ctx.tx["injected"].to_numpy())
    ctx.tx["comp_id"] = 7
    try:
        shuf = b.make_batch(rows)
    finally:
        for c in saved:
            ctx.tx[c] = saved[c]
    assert ref.keys() == shuf.keys()
    for k in ref:
        assert torch.equal(ref[k], shuf[k]), (name, k)


def test_prediction_for_a_row_ignores_the_future(built, ctx):
    """Truncating the table after a row leaves that row's logit unchanged."""
    name, b = built
    cut = 420
    rows = np.array([40, 150, 300, 419])
    tx = ctx.tx.iloc[:cut].copy()
    cut_ctx = Context("synthetic", "SANITISED", tx, ctx.acc, ctx.y[:cut], ctx.split[:cut],
                      AccountEvents.build(tx, "SANITISED", n_acc=N_ACC), ctx.profile, ctx.plan, ctx.val_sub,
                      {s: r[r < cut] for s, r in ctx.rows.items()}, {g: f[:cut] for g, f in ctx._feat.items()})
    bc = build(name, cut_ctx)
    with torch.no_grad():
        want = b.model(b.make_batch(rows))
        got = b.model(bc.make_batch(rows))
    assert torch.allclose(want, got, atol=1e-4), name


def test_seq_pretrained_forward():
    m = seqclf.SeqPretrained(64, 6, 13)
    batch = {"state_src": torch.randn(5, 64), "state_dst": torch.randn(5, 64), "surp_src": torch.randn(5, 6),
             "surp_dst": torch.randn(5, 6), "hist": torch.rand(5, 2), "seed_x": torch.randn(5, 13)}
    assert m(batch).shape == (5,)


# --------------------------------------------------------------------------- training and predictions


def test_fit_smoke_trains_restores_best_and_predicts_every_row(ctx, tmp_path):
    torch.manual_seed(0)
    b = build("sage", ctx)
    cfg = FitConfig(max_epochs=3, patience=2, batch_size=32, n_neg=150, amp=False, prefetch=1)
    res = fit(b.model, b.make_batch, ctx.plan, ctx.val_sub, ctx.y, device="cpu", seed=0, cfg=cfg, verbose=False)
    assert 1 <= res.epochs_run <= 3 and all(np.isfinite(r["train_loss"]) for r in res.log)
    assert res.best_val_sub_ap == max(r["val_sub_ap"] for r in res.log)
    scores = {s: predict(b.model, b.make_batch, ctx.rows[s], "cpu", 64, 1) for s in ("val", "test")}
    assert all(np.isfinite(v).all() for v in scores.values())
    write_predictions(tmp_path, ctx.tx["row_id"].to_numpy(), ctx.split, ctx.rows, scores)
    for s in ("val", "test"):
        p = pd.read_parquet(tmp_path / f"preds_{s}.parquet")
        assert p["row_id"].dtype == np.int32 and p["score"].dtype == np.float32
        assert sorted(p["row_id"]) == sorted(ctx.tx["row_id"][ctx.split == s])  # every row exactly once


def test_fit_is_reproducible(ctx):
    cfg = FitConfig(max_epochs=1, batch_size=32, n_neg=100, amp=False, prefetch=1)
    out = []
    for _ in range(2):
        torch.manual_seed(1)
        b = build("multi_gin", ctx)
        fit(b.model, b.make_batch, ctx.plan, ctx.val_sub, ctx.y, device="cpu", seed=1, cfg=cfg, verbose=False)
        out.append(predict(b.model, b.make_batch, ctx.rows["test"][:50], "cpu", 64, 1))
    assert np.allclose(out[0], out[1], atol=1e-5)
