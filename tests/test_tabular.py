"""Tabular baselines: column selection, seeded downsampling, fits on a synthetic table, SANITISED hygiene."""

import numpy as np
import pandas as pd

from amlgnn import sanitize
from amlgnn.models import tabular as tb


def synth(n: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "T_log_amount": rng.normal(size=n), "T_src_is_merchant": rng.integers(0, 2, n).astype(np.float32),
        "T_dst_is_merchant": rng.integers(0, 2, n).astype(np.float32),
        "P_src_age": rng.normal(size=n), "P_src_occupation": pd.Categorical(rng.choice(["a", "b", None], n)),
        "B_src_amt_z": rng.normal(size=n), "B_peer_src_amt_z": rng.normal(size=n),
        "B_src_cnt_1d": rng.poisson(2, n).astype(float), "G_src_outdeg_1d": rng.poisson(1, n).astype(float),
        "G_src_passthru_1d_lratio": rng.normal(size=n), "B_src_new_counterparty": rng.integers(0, 2, n).astype(float),
        "R_n_prior_pair": rng.poisson(1, n).astype(float),
    })
    logit = 1.5 * X["B_src_amt_z"] + 0.8 * X["G_src_passthru_1d_lratio"] - 4
    y = (rng.random(n) < 1 / (1 + np.exp(-logit.to_numpy()))).astype(np.int8)
    split = np.array(["train"] * int(.6 * n) + ["val"] * int(.2 * n) + ["test"] * (n - int(.6 * n) - int(.2 * n)))
    return X, y, split


def test_select_columns_groups_and_drop_type():
    X, _, _ = synth()
    cols = tb.select_columns(X.columns, "TP")
    assert all(c[0] in "TP" for c in cols)
    nt = tb.select_columns(X.columns, "TPBRG", drop_type=True)
    assert not any(c in nt for c in ("T_src_is_merchant", "T_dst_is_merchant"))
    assert not any(c.startswith(("P_", "B_peer_")) for c in nt)
    assert "B_src_amt_z" in nt
    sanitize.assert_clean(nt)


def test_downsample_keeps_positives_train_only_and_is_seeded():
    X, y, split = synth()
    a = tb.sample_train_index(y, split, 0, n_neg=500)
    b = tb.sample_train_index(y, split, 0, n_neg=500)
    c = tb.sample_train_index(y, split, 1, n_neg=500)
    assert (a == b).all() and not (a == c).all()
    assert (split[a] == "train").all()
    assert set(np.flatnonzero((split == "train") & (y == 1))) <= set(a)
    assert (y[a] == 0).sum() == 500


def test_models_emit_full_split_scores_and_beat_chance():
    X, y, split = synth()
    nval, ntest = (split == "val").sum(), (split == "test").sum()
    base = y[split == "val"].mean()
    p = {"depth": 6, "lr": 0.1, "min_child": 20, "scale_pos_weight": 1.0}
    for r in (
        tb.fit_tree("lgbm", X, y, split, {**p, "depth": 15}, 0, n_neg=2000, max_rounds=50, early_stop=10),
        tb.fit_tree("xgb", X, y, split, p, 0, n_neg=2000, max_rounds=50, early_stop=10),
        tb.fit_lr(X, y, split, 0, n_neg=2000),
        tb.fit_rf(X, y, split, 0, n_neg=2000, n_trees=30),
        tb.fit_mlp(X, y, split, 0, n_neg=2000, epochs=15, batch=128, lr=3e-3),
    ):
        assert len(r.val_score) == nval and len(r.test_score) == ntest
        assert r.val_score.dtype == np.float32 and np.isfinite(r.val_score).all()
        assert r.val_ap > 1.5 * base


def test_legacy_rule_uses_at_most_five_inputs():
    X, y, split = synth()
    r, w = tb.legacy_rule(X, y, split, 0, n_neg=2000)
    assert 0 < len(w) <= 5 and set(w) == set(tb.LEGACY_RULE_INPUTS)
    assert r.val_ap > y[split == "val"].mean()


def test_dense_encoder_is_train_fitted_and_handles_missing():
    X, _, _ = synth()
    enc = tb.Dense(list(X.columns)).fit(X.iloc[:100])
    Z = enc.transform(X.iloc[100:])
    assert np.isfinite(Z).all() and Z.shape[1] == len(enc.num_cols) + len(enc.cats["P_src_occupation"]) + 1
