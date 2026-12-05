"""ED-MSGNN on synthetic data: deviation-gated attention, rank loss, pair history, every run of the table
(shape, finiteness, batch invariance, causality, label independence), the surprise-/text-free forward pass, gates,
training smoke with the rank loss and the gates file. No real artifacts, no GPU."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from amlgnn import edmsgnn_runs as er
from amlgnn.features import time_key
from amlgnn.models.edmsgnn import EDConfig, EDDims, EDMSGNN, make_aux_loss, rank_loss
from amlgnn.models.layers import TIME_DIM, DeviationGatedLayer
from amlgnn.neural_runs import Context
from amlgnn.sequences import AccountEvents
from amlgnn.train import FitConfig, fit
from test_neural import N_ACC, small_ctx

N_HEADS, TEXT_DIM = 6, 8


# --------------------------------------------------------------------------- layer


def test_gated_attention_hand_value():
    """Zero attention parameters except the gate: alpha = softmax(g_j), g_j = w^T s_j; message = x_j."""
    torch.manual_seed(0)
    L = DeviationGatedLayer(d=4, x_dim=1, s_dim=2, heads=1, surprise="gated")
    with torch.no_grad():
        for m in (L.w_q, L.w_k, L.w_e):
            for lin in m:
                lin.weight.zero_()
        for k in range(2):
            L.a[k].zero_()
            L.w_m[k].weight.zero_(); L.w_m[k].bias.zero_()
            L.w_m[k].weight[0, 4] = 1.0            # message component 0 = x_j  (input = [h(4) | x(1) | Phi(16) | s(2)])
            L.gate[k].weight.copy_(torch.tensor([[1.0, 0.0]])); L.gate[k].bias.zero_()
    h = torch.zeros(3, 4)
    edge_index = torch.tensor([[0, 1], [2, 2]])      # 0 -> 2 and 1 -> 2 (node 2 has two in-neighbours)
    x = torch.tensor([[10.0], [20.0]])
    ex = torch.cat([x, torch.zeros(2, TIME_DIM)], -1)
    es = torch.tensor([[0.0, 5.0], [1.0, 5.0]])      # gate scores 0 and 1
    agg_in = L._direction(0, h, edge_index[0], edge_index[1], ex, es)
    a = torch.softmax(torch.tensor([0.0, 1.0]), 0)
    assert agg_in[2, 0].item() == pytest.approx((a[0] * 10 + a[1] * 20).item(), rel=1e-5)
    assert torch.equal(agg_in[:2], torch.zeros(2, 4))  # nodes without in-neighbours: zero aggregate
    # a high-surprise edge gets more weight than with the gate off
    L2 = DeviationGatedLayer(d=4, x_dim=1, s_dim=2, heads=1, surprise="feature")
    assert L2.gate is None


def test_surprise_none_layer_ignores_es():
    L = DeviationGatedLayer(d=8, x_dim=3, s_dim=4, heads=2, surprise="none").eval()
    h, ei = torch.randn(5, 8), torch.tensor([[0, 1, 3], [2, 2, 4]])
    ex = torch.randn(3, 3 + TIME_DIM)
    ref = L(h, ei, ex, None)
    assert torch.allclose(ref, L(h, ei, ex, torch.full((3, 4), float("nan"))))
    with pytest.raises(ValueError):
        DeviationGatedLayer(8, 3, 4, 2, surprise="bogus")


# --------------------------------------------------------------------------- loss


def test_rank_loss_hand_value_and_zero_cases():
    z = torch.tensor([1.0, 0.0, 3.0, -1.0, 2.0])
    y = torch.tensor([1, 0, 0, 0, 1])
    pid = torch.tensor([7, 7, 7, 8, 9])
    # positive 0 (pair 7) vs negatives 1, 2 (pair 7); positive 4 (pair 9) has no negative on its pair
    want = np.mean([np.log1p(np.exp(0.0 - 1.0)), np.log1p(np.exp(3.0 - 1.0))])
    assert rank_loss(z, y, pid).item() == pytest.approx(want, rel=1e-5)
    assert rank_loss(z, torch.zeros(5), pid).item() == 0.0
    assert rank_loss(z, y, torch.arange(5)).item() == 0.0
    zz = z.clone().requires_grad_()
    rank_loss(zz, y, torch.arange(5)).backward()  # still differentiable when empty
    assert zz.grad is not None


def test_aux_hook_is_lambda_times_rank_loss():
    pair_id = np.array([0, 0, 1, 1, 1])
    aux = make_aux_loss(pair_id, 0.5)
    logit, rows, y = torch.tensor([0.2, 1.0, 0.0]), np.array([0, 1, 2]), torch.tensor([1, 0, 0])
    assert aux(logit, rows, y).item() == pytest.approx(0.5 * rank_loss(logit, y, torch.tensor([0, 0, 1])).item())


# --------------------------------------------------------------------------- pair history


@pytest.fixture(scope="module")
def ctx():
    c = small_ctx()
    rng = np.random.default_rng(5)
    n = len(c.tx)
    c._feat["TBRGX"] = rng.normal(size=(n, 16)).astype(np.float32)
    c.feat_names = {"T": ["T_a", "T_src_is_merchant", "T_dst_is_merchant", "T_d", "T_e", "T_f"],
                    "TBRG": [f"B_{i}" for i in range(14)], "TBRGX": [f"X_{i}" for i in range(16)]}
    c.feat_names["TBRG"][0] = "T_src_is_merchant"
    c.beh = {"beh_state_src": rng.normal(size=(n, 64)).astype(np.float32), "beh_state_dst": rng.normal(size=(n, 64)).astype(np.float32),
             "beh_surp_src": rng.normal(size=(n, N_HEADS)).astype(np.float32), "beh_surp_dst": rng.normal(size=(n, N_HEADS)).astype(np.float32),
             "beh_hist": rng.integers(0, 33, (n, 2)).astype(np.float32)}
    c.text = rng.normal(size=(N_ACC, TEXT_DIM)).astype(np.float32)
    return c


def test_pair_history_matches_brute_force(ctx):
    tx = ctx.tx
    h = er.PairHistory(tx, "SANITISED", ctx.split == "train", k=8)
    tk, unit = time_key(tx, "SANITISED")
    pair, src, dst = tx["pair_id"].to_numpy(), tx["src"].to_numpy(), tx["dst"].to_numpy()
    rows = np.random.default_rng(1).choice(len(tx), 120, replace=False)
    b = h(rows)
    for i, r in enumerate(rows):
        earlier = np.flatnonzero((pair == pair[r]) & (tk < tk[r]))          # strictly earlier time key
        assert b["pair_cnt"][i].item() == pytest.approx(np.log1p(len(earlier)), rel=1e-6)
        last = earlier[np.argsort(tk[earlier], kind="stable")][-8:]
        valid = b["pair_valid"][i].numpy()
        assert valid.sum() == len(last)
        got_dt = np.sort(b["pair_dt"][i].numpy()[valid])
        assert np.allclose(got_dt, np.sort((tk[r] - tk[last]) * unit))
        # same-direction flag: sender/receiver order equals the seed's
        same_want = np.sort(((src[last] == src[r]) & (dst[last] == dst[r])).astype(int))
        assert np.array_equal(np.sort(b["pair_same"][i].numpy()[valid].astype(int)), same_want)
        assert (b["pair_dt"][i].numpy()[valid] > 0).all()                  # never the seed or the future


# --------------------------------------------------------------------------- model sweep


def build_named(name, ctx):
    spec = replace(er.RUNS[name], view="SANITISED")
    return er.build_ed(spec, ctx, beh=ctx.beh, text=ctx.text, surp=(ctx.beh["beh_surp_src"], ctx.beh["beh_surp_dst"]))


NAMES = sorted(er.RUNS)


@pytest.fixture(scope="module", params=NAMES)
def built(request, ctx):
    torch.manual_seed(0)
    b = build_named(request.param, ctx)
    b.model.eval()
    return request.param, b


def test_run_table_matches_spec():
    assert {"edmsgnn", "edmsgnn_raw", "edmsgnn_no_flow", "edmsgnn_no_pair", "edmsgnn_no_beh", "edmsgnn_nosem",
            "edmsgnn_only_flow", "edmsgnn_only_pair", "edmsgnn_only_beh", "edmsgnn_surp_feature", "edmsgnn_surp_none",
            "edmsgnn_surp_cohort", "edmsgnn_beh_scratch", "edmsgnn_no_time", "edmsgnn_no_rank", "edmsgnn_lam005", "edmsgnn_lam05", "edmsgnn_bce", "edmsgnn_wbce",
            "edmsgnn_concat", "edmsgnn_burst", "edmsgnn_no_tab", "edmsgnn_sem_profile", "edmsgnn_no_type",
            "edmsgnn_nosem_surp_none"} == set(er.RUNS)
    assert er.RUNS["edmsgnn"].seeds == (0, 1, 2, 3, 4) and er.RUNS["edmsgnn_no_beh"].seeds == (0, 1, 2)
    assert er.RUNS["edmsgnn_no_rank"].lam_rank == 0.0 and er.RUNS["edmsgnn"].lam_rank == 0.05 and er.RUNS["edmsgnn_lam05"].lam_rank == 0.5


def test_forward_shape_finite_and_gates(built, ctx):
    name, b = built
    rows = ctx.rows["val"][:40]
    z = b.model(b.make_batch(rows))
    assert z.shape == (40,) and torch.isfinite(z).all()
    beta = b.model.last_beta
    assert beta.shape == (40, len(b.model.cfg.streams))
    assert torch.allclose(beta.sum(-1), torch.ones(40), atol=1e-5)
    if name == "edmsgnn_only_flow":
        assert torch.allclose(beta, torch.ones_like(beta))


def test_batch_invariance(built, ctx):
    name, b = built
    rows = ctx.rows["test"][:24]
    with torch.no_grad():
        full = b.model(b.make_batch(rows))
        for i in (0, 9, 23):
            alone = b.model(b.make_batch(rows[i:i + 1]))
            assert alone.item() == pytest.approx(full[i].item(), abs=3e-4), name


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


def test_prediction_ignores_the_future(built, ctx):
    name, b = built
    cut = 420
    rows = np.array([40, 150, 300, 419])
    tx = ctx.tx.iloc[:cut].copy()
    c2 = Context("synthetic", "SANITISED", tx, ctx.acc, ctx.y[:cut], ctx.split[:cut],
                 AccountEvents.build(tx, "SANITISED", n_acc=N_ACC), ctx.profile, ctx.plan, ctx.val_sub,
                 {s: r[r < cut] for s, r in ctx.rows.items()}, {g: f[:cut] for g, f in ctx._feat.items()})
    c2.feat_names = ctx.feat_names
    c2.beh = {k: v[:cut] for k, v in ctx.beh.items()}
    c2.text = ctx.text
    bc = build_named(name, c2)
    bc.model.load_state_dict(b.model.state_dict())
    bc.model.eval()
    with torch.no_grad():
        want = b.model(b.make_batch(rows))
        got = bc.model(bc.make_batch(rows))
    assert torch.allclose(want, got, atol=1e-4), name


# --------------------------------------------------------------------------- run-specific behaviour


def test_surprise_none_without_semantic_or_beh_never_reads_surprise_or_text(ctx):
    """With ``surprise: none`` and the semantic stream off, the forward pass does not read the
    surprise or text tensors (the behaviour stream, which reads the seed's own surprise by design, is off too)."""
    spec = replace(er.RUNS["edmsgnn"], streams=("flow", "pair"), surprise="none")
    b = er.build_ed(spec, ctx, beh=ctx.beh, text=ctx.text, surp=(ctx.beh["beh_surp_src"], ctx.beh["beh_surp_dst"]))
    b.model.eval()
    batch = b.make_batch(ctx.rows["val"][:20])
    assert not {"edge_surp", "node_text", "surp_src", "surp_dst", "state_src"} & set(batch)  # not even built
    with torch.no_grad():
        ref = b.model(batch)
        poisoned = dict(batch)
        poisoned.update(edge_surp=torch.full((batch["edge_x"].shape[0], 2 * N_HEADS), float("nan")),
                        node_text=torch.full((batch["node_p"].shape[0], TEXT_DIM), float("nan")),
                        surp_src=torch.full((20, N_HEADS), float("nan")), surp_dst=torch.full((20, N_HEADS), float("nan")))
        assert torch.equal(ref, b.model(poisoned))


def test_gated_variant_uses_edge_surprise_and_gate_gets_gradient(ctx):
    b = build_named("edmsgnn_no_beh", ctx)
    b.model.train()
    batch = b.make_batch(ctx.rows["train"][:30])
    assert "edge_surp" in batch and batch["edge_surp"].shape[1] == 2 * N_HEADS
    batch["edge_surp"].requires_grad_()
    b.model(batch).sum().backward()
    assert batch["edge_surp"].grad is not None and batch["edge_surp"].grad.abs().sum() > 0
    g = b.model.flow[0].gate[0].weight.grad
    assert g is not None and g.abs().sum() > 0


def test_surprise_variants_differ_in_parameters(ctx):
    n = {k: build_named(k, ctx).n_params for k in ("edmsgnn", "edmsgnn_surp_feature", "edmsgnn_surp_none")}
    assert n["edmsgnn"] > n["edmsgnn_surp_feature"] > n["edmsgnn_surp_none"]


def test_no_time_zeroes_phi_and_no_type_neutralises_type(ctx):
    b = build_named("edmsgnn_no_time", ctx)
    assert b.model.phi(torch.tensor([5.0, 9e5])).abs().sum() == 0
    t = build_named("edmsgnn_no_type", ctx)
    assert "sem" not in t.model.cfg.streams and t.info["no_type"]
    batch = t.make_batch(ctx.rows["val"][:20])
    assert float(batch["node_p"].abs().sum()) == 0.0                       # P(acc) zeroed
    assert float(batch["edge_x"][:, [1, 2]].abs().sum()) == 0.0            # merchant flags constant (T columns 1, 2)
    assert float(batch["seed_x"][:, 0].abs().sum()) == 0.0                 # seed's merchant column (TBRG column 0 here)
    assert "node_text" not in batch


def test_feature_groups_for_burst_and_no_tab(ctx):
    assert build_named("edmsgnn_burst", ctx).info["seed_dim"] == 16
    assert build_named("edmsgnn_no_tab", ctx).info["seed_dim"] == 6
    assert build_named("edmsgnn", ctx).info["seed_dim"] == 14


def test_concat_fusion_has_no_gate_and_scratch_has_no_cache_keys(ctx):
    c = build_named("edmsgnn_concat", ctx)
    assert not hasattr(c.model, "gate") and hasattr(c.model, "merge")
    s = build_named("edmsgnn_beh_scratch", ctx)
    batch = s.make_batch(ctx.rows["val"][:8])
    assert {"ctx", "valid", "tgt", "prof"} <= set(batch) and "state_src" not in batch and "edge_surp" not in batch


# --------------------------------------------------------------------------- training smoke, gates file


def test_fit_with_rank_loss_predicts_and_writes_gates(ctx, tmp_path):
    torch.manual_seed(0)
    spec = replace(er.RUNS["edmsgnn"], view="SANITISED")
    b = er.build_ed(spec, ctx, beh=ctx.beh, text=ctx.text, surp=(ctx.beh["beh_surp_src"], ctx.beh["beh_surp_dst"]))
    cfg = FitConfig(max_epochs=2, patience=2, batch_size=32, n_neg=100, amp=False, prefetch=1)
    seen = []
    aux0 = make_aux_loss(ctx.tx["pair_id"].to_numpy(), 0.5)

    def aux(logit, rows, y):
        v = aux0(logit, rows, y)
        seen.append(float(v.detach()))
        return v

    res = fit(b.model, b.make_batch, ctx.plan, ctx.val_sub, ctx.y, device="cpu", seed=0, cfg=cfg, verbose=False, aux_loss=aux)
    assert res.epochs_run >= 1 and all(np.isfinite(r["train_loss"]) for r in res.log)
    assert seen and all(np.isfinite(seen)) and max(seen) > 0               # the rank term was active on some batch
    rid = ctx.tx["row_id"].to_numpy()
    out = {s: er.predict_with_gates(b.model, b.make_batch, ctx.rows[s], "cpu", 64, 1) for s in ("val", "test")}
    er.write_gates(tmp_path, rid, ctx.rows, {s: v[1] for s, v in out.items()}, b.model.cfg.streams)
    for s in ("val", "test"):
        g = pd.read_parquet(tmp_path / f"gates_{s}.parquet")
        assert list(g.columns) == ["row_id", "beta_flow", "beta_pair", "beta_beh", "beta_sem"]
        assert sorted(g["row_id"]) == sorted(rid[ctx.split == s])
        assert np.allclose(g.iloc[:, 1:].sum(axis=1), 1.0, atol=1e-5)
        assert np.isfinite(out[s][0]).all()


def test_fit_without_aux_is_unchanged(ctx):
    """``aux_loss`` is optional: a zero auxiliary loss leaves ``fit`` unchanged."""
    cfg = FitConfig(max_epochs=1, batch_size=32, n_neg=100, amp=False, prefetch=1)
    out = []
    for aux in (None, lambda logit, rows, y: logit.sum() * 0.0):
        torch.manual_seed(1)
        b = build_named("edmsgnn_only_pair", ctx)
        fit(b.model, b.make_batch, ctx.plan, ctx.val_sub, ctx.y, device="cpu", seed=1, cfg=cfg, verbose=False, aux_loss=aux)
        out.append(er.predict_with_gates(b.model, b.make_batch, ctx.rows["test"][:40], "cpu", 64, 1)[0])
    assert np.allclose(out[0], out[1], atol=1e-6)


# --------------------------------------------------------------------------- review fixes: no_flow, surp_cohort, lr


def test_no_flow_keeps_stream_with_zero_message_passing_layers(ctx):
    full, nf = build_named("edmsgnn", ctx), build_named("edmsgnn_no_flow", ctx)
    assert "flow" in nf.model.cfg.streams and len(nf.model.flow) == 0 and len(full.model.flow) == 2
    assert nf.n_params < full.n_params
    nf.model.eval()
    batch = nf.make_batch(ctx.rows["val"][:20])
    assert "edge_surp" not in batch                                    # no layer, so no edge surprise is built
    with torch.no_grad():
        ref = nf.model(batch)
        scrambled = dict(batch)
        scrambled["edge_x"] = torch.randn_like(batch["edge_x"]) * 9      # message passing is gone: edges cannot matter
        scrambled["edge_dt"] = batch["edge_dt"] * 0 + 5.0
        assert torch.equal(ref, nf.model(scrambled))
        for key in ("seed_x", "node_p"):                                # the seed's own features and profiles still do
            other = dict(batch)
            other[key] = batch[key] + 1.0
            assert not torch.allclose(ref, nf.model(other)), key


def test_surp_cohort_feeds_edges_and_behaviour_stream(ctx, tmp_path, monkeypatch):
    rng = np.random.default_rng(11)
    n = len(ctx.tx)
    coh = (rng.normal(size=(n, N_HEADS)).astype(np.float32), rng.normal(size=(n, N_HEADS)).astype(np.float32))
    np.save(tmp_path / "beh_surp_src_cohort.npy", coh[0])
    np.save(tmp_path / "beh_surp_dst_cohort.npy", coh[1])
    monkeypatch.setattr(er, "artifacts_dir", lambda dataset: tmp_path)
    spec = replace(er.RUNS["edmsgnn_surp_cohort"], view="SANITISED")
    b = er.build_ed(spec, ctx, beh=ctx.beh, text=ctx.text)
    rows = ctx.rows["val"][:25]
    batch = b.make_batch(rows)
    assert torch.equal(batch["surp_src"], torch.from_numpy(coh[0][rows]))          # behaviour stream: cohort
    assert torch.equal(batch["surp_dst"], torch.from_numpy(coh[1][rows]))
    assert torch.equal(batch["state_src"], torch.from_numpy(ctx.beh["beh_state_src"][rows]))  # states unchanged
    ref = er.build_ed(replace(spec, surp_source="learned"), ctx, beh=ctx.beh, text=ctx.text, surp=coh)
    rb = ref.make_batch(rows)
    assert torch.equal(batch["edge_surp"], rb["edge_surp"])                         # edges: cohort too
    learned = er.build_ed(replace(spec, surp_source="learned"), ctx, beh=ctx.beh, text=ctx.text).make_batch(rows)
    assert torch.equal(learned["surp_src"], torch.from_numpy(ctx.beh["beh_surp_src"][rows]))
    assert not torch.equal(learned["surp_src"], batch["surp_src"]) and not torch.equal(learned["edge_surp"], batch["edge_surp"])


class _Stop(Exception):
    pass


@pytest.fixture
def trial_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "trial_path", lambda ds, name, view, lr, variant="default", bs=0: tmp_path / f"{name}_{view}_{variant}_{bs}_{lr:g}.pt")
    return tmp_path


def _save_trials(ctx, fc, aps):
    for lr, ap in aps.items():
        torch.save({"lr": lr, "val_sub_ap": ap}, er.trial_path(ctx.dataset, "edmsgnn", "SANITISED", lr, "wp9", fc.batch_size))


def test_ablation_without_edmsgnn_trials_fails_with_clear_message_before_training(ctx, trial_cache, monkeypatch):
    monkeypatch.setattr(er, "train_ed", lambda *a, **k: pytest.fail("must not train"))
    with pytest.raises(FileNotFoundError, match="edmsgnn.*missing|missing.*Run `edmsgnn` first"):
        er.run_ed("edmsgnn_no_beh", replace(ctx), "cpu", FitConfig(batch_size=32))


def test_inherited_lr_is_the_edmsgnn_winner(ctx, trial_cache):
    fc = FitConfig(batch_size=32)
    _save_trials(ctx, fc, {3e-4: 0.40, 1e-3: 0.31})
    assert er.inherited_lr(ctx, fc) == 3e-4
    _save_trials(ctx, fc, {3e-4: 0.20, 1e-3: 0.31})
    assert er.inherited_lr(ctx, fc) == 1e-3


def test_ablation_seed0_is_trained_fresh_with_inherited_lr_and_tuned_runs_tune(ctx, trial_cache, monkeypatch):
    fc = FitConfig(batch_size=32)
    _save_trials(ctx, fc, {3e-4: 0.20, 1e-3: 0.31})
    calls = []

    def fake_train(name, spec, c, lr, device, cfg, seed):
        calls.append((name, lr, seed))
        raise _Stop

    monkeypatch.setattr(er, "train_ed", fake_train)
    monkeypatch.setattr(er, "make_run_dir", lambda cfg, force=False: type("R", (), {"skip": False, "path": trial_cache})())
    with pytest.raises(_Stop):
        er.run_ed("edmsgnn_no_beh", ctx, "cpu", fc, seeds=[0])
    assert calls == [("edmsgnn_no_beh", 1e-3, 0)]                      # fresh seed-0 run, no tuning trial, edmsgnn's lr
    assert not list(trial_cache.glob("edmsgnn_no_beh*"))               # no trial cache written for ablations
    calls.clear()
    monkeypatch.setattr(er, "train_ed", lambda name, spec, c, lr, device, cfg, seed: (calls.append((name, lr, seed)),
                                                                                       {"lr": lr, "val_sub_ap": 0.1 + lr, "best_epoch": 0,
                                                                                        "epochs_run": 1, "stopped": "x"})[1])
    monkeypatch.setattr(er, "update_hparams", lambda rows: (_ for _ in ()).throw(_Stop()))
    with pytest.raises(_Stop):
        er.run_ed("edmsgnn", ctx, "cpu", fc, seeds=[0], force=True)
    assert sorted(c[1] for c in calls) == [3e-4, 1e-3] and {c[2] for c in calls} == {0}   # tuned: both lrs, seed 0
