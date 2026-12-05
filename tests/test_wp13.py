"""AMLWorld models: no-profile features, within-currency amounts, tail-removed scoring, results table."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from amlgnn import data, features, sanitize, wp13
from amlgnn.models import behaviour as bh
from test_features import synth

PROFILE_COLS = ["age", "education", "gender", "marital", "occupation", "m_type", "m_capital", "m_industry", "m_status",
                "m_est_date", "m_legal_rep"]


def aml_synth(n: int = 1200, n_acc: int = 25):
    """Synthetic AMLWorld-like table: no profile columns, three currencies, merchants never flagged."""
    tx, acc = synth(n=n, n_acc=n_acc)
    rng = np.random.default_rng(3)
    tx["pay_cur"] = pd.Categorical(rng.choice(["US Dollar", "Euro", "Yen"], n))
    tx["recv_cur"] = tx["pay_cur"]
    tx["amount"] = np.round(tx["amount"] * np.where(tx["pay_cur"] == "Yen", 100.0, 1.0), 2)
    acc = acc.drop(columns=PROFILE_COLS)
    acc["is_merchant"] = False
    return tx, acc


@pytest.fixture(scope="module")
def aml():
    tx, acc = aml_synth()
    stats = features.fit_currency_stats(tx)
    feat = features.compute(tx, acc, "SANITISED", ("T", "B", "R", "G"), cur_stats=stats)
    return tx, acc, stats, feat


def test_no_profile_columns_and_currency_one_hot(aml):
    _, _, _, feat = aml
    cols = list(feat.columns)
    assert not any(c.startswith(("P_", "B_peer_")) or "is_merchant" in c for c in cols)
    assert {"T_cur=US Dollar", "T_cur=Euro", "T_cur=Yen"} <= set(cols)
    sanitize.assert_clean(cols)


def test_group_p_is_refused_without_profiles():
    tx, acc = aml_synth(n=200)
    with pytest.raises(ValueError, match="profiles"):
        features.compute(tx, acc, "SANITISED", ("T", "P"))


def test_log_amount_standardised_within_currency_on_train(aml):
    tx, _, _, feat = aml
    tr = (tx["split"] == "train").to_numpy()
    for cur in tx["pay_cur"].cat.categories:
        m = tr & (tx["pay_cur"] == cur).to_numpy()
        v = feat.loc[m, "T_log_amount"].to_numpy(np.float64)
        assert abs(v.mean()) < 1e-3 and abs(v.std() - 1) < 1e-2, cur


def test_currency_stats_use_train_rows_only():
    tx, _ = aml_synth(n=400)
    base = features.fit_currency_stats(tx)
    shifted = tx.copy()
    shifted.loc[(shifted["split"] != "train").to_numpy(), "amount"] *= 1000.0
    for a, b in zip(base, features.fit_currency_stats(shifted)):
        np.testing.assert_array_equal(a, b)


def test_future_independence_no_profile(aml):
    tx, acc, stats, feat = aml
    for cut in (1, 37, 600, 1000):
        f = features.compute(tx.iloc[:cut].copy(), acc, "SANITISED", ("T", "B", "R", "G"), cur_stats=stats)
        pd.testing.assert_frame_equal(f, feat.iloc[:cut].reset_index(drop=True))


def test_label_independence_no_profile(aml):
    tx, acc, stats, feat = aml
    shuf = tx.copy()
    shuf["y"] = np.random.default_rng(2).permutation(shuf["y"].to_numpy())
    pd.testing.assert_frame_equal(feat, features.compute(shuf, acc, "SANITISED", ("T", "B", "R", "G"), cur_stats=stats))


def test_transxion_columns_unchanged_by_the_no_profile_branch():
    tx, acc = synth(n=300)
    cols = list(features.compute(tx, acc, "SANITISED", ("T",), ref_date=pd.Timestamp("2025-12-31")).columns)
    assert "T_src_is_merchant" in cols and not any(c.startswith("T_cur=") for c in cols)


def test_load_profile_is_a_constant_column_for_amlworld():
    p = data.load_profile("amlworld", 7)
    assert p.shape == (7, 1) and (p == 1).all() and p.dtype == np.float32


def test_frequency_nll_handles_more_formats_than_transxion():
    n = 50
    tgt = np.zeros((n, len(bh.COLS)), np.uint8)
    tgt[:, bh.COL["fmt"]] = np.arange(n) % 7  # AMLWorld has 7 payment formats
    tok = bh.Tokens(inp=tgt, tgt=tgt, group=np.zeros(n, np.int64), split=np.zeros(n, np.uint8),
                    edges=bh.Edges(np.zeros(1), np.zeros(1)))
    out = bh.frequency_nll(tok, bh.HEADS_NOTYPE, None, 1)
    assert out.shape == (n, len(bh.HEADS_NOTYPE)) and np.isfinite(out).all()


# --------------------------------------------------------------------------- tail-removed scoring


def _run_dir(tmp_path, tx, rng):
    rd = tmp_path / "wp13_demo_sanitised_default_s0"
    rd.mkdir()
    cfg = {"dataset": "amlworld", "view": "SANITISED", "seed": 0, "device": "cpu", "wp": "wp13", "model": "demo",
           "variant": "default", "paths": {"data_root": "data", "artifacts": "artifacts", "results": str(tmp_path)}, "params": {}}
    (rd / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    for sp in ("val", "test"):
        ids = tx.loc[tx["split"] == sp, "row_id"].to_numpy()
        pd.DataFrame({"row_id": ids, "score": rng.random(len(ids)).astype(np.float32)}).to_parquet(rd / f"preds_{sp}.parquet", index=False)
    return rd


def test_score_notail_drops_the_tail_and_scores_the_rest(tmp_path):
    rng = np.random.default_rng(0)
    days = {"2022-09-01": 400, "2022-09-02": 400, "2022-09-03": 400, "2022-09-04": 12}
    ts = np.concatenate([np.full(c, np.datetime64(d + "T12:00:00", "s")) for d, c in days.items()])
    n = len(ts)
    tx = pd.DataFrame({
        "row_id": np.arange(n, dtype=np.int32), "ts": pd.Series(ts).astype("datetime64[s]"),
        "split": pd.Categorical(data.split_labels(n), categories=list(data.SPLITS)),
        "y": (rng.random(n) < 0.05).astype(np.int8), "injected": False, "src": rng.integers(0, 9, n).astype(np.int32),
        "comp_id": -1, "typology": pd.Categorical([""] * n)})
    tx.loc[tx.index[-12:], "y"] = 1                                    # the tail is nearly all laundering
    acc = pd.DataFrame({"acc": np.arange(9, dtype=np.int32), "is_merchant": False})
    start = pd.Timestamp("2022-09-04")                                 # days need >= 100 transactions in this test
    rd = _run_dir(tmp_path, tx, rng)
    m = wp13.score_notail(rd, tx, acc, n_boot=0, min_day_tx=100)
    nt = tmp_path / "wp13_demo_sanitised_notail_s0"
    kept_test = tx[(tx["split"] == "test") & (tx["ts"] < start)]
    assert m["n_test"] == len(kept_test)
    assert len(pd.read_parquet(nt / "preds_test.parquet")) == len(kept_test)
    assert pd.read_parquet(nt / "preds_test.parquet")["row_id"].isin(tx.loc[tx["ts"] >= start, "row_id"]).sum() == 0
    assert yaml.safe_load((nt / "config.yaml").read_text())["variant"] == "notail"
    # idempotent: a second call reads the finished metrics instead of rescoring
    assert wp13.score_notail(rd, tx, acc, n_boot=0, min_day_tx=100)["n_test"] == m["n_test"]
    assert m["stage_b"]["auc"] is None                                # Stage B is undefined; the one-liner must not break
    assert "ap=" in wp13.fmt_metrics(m)


# --------------------------------------------------------------------------- results table


def test_results_table_has_our_rows_then_published_rows(tmp_path):
    for variant in ("default", "notail"):
        for seed in (0, 1):
            d = tmp_path / f"wp13_lgbm_all_sanitised_{variant}_s{seed}"
            d.mkdir()
            (d / "config.yaml").write_text(yaml.safe_dump({"dataset": "amlworld", "wp": "wp13", "model": "lgbm_all", "view": "SANITISED",
                                                         "variant": variant, "seed": seed}), encoding="utf-8")
            (d / "metrics.json").write_text(json.dumps({"ap": 0.3 + 0.1 * seed, "auc": 0.9, "f1": 0.4, "recall@0.5%": 0.2}), encoding="utf-8")
    t = wp13.results_table(tmp_path)
    ours, pub = t[t["source"] == "this work"], t[t["variant"] == "published"]
    assert list(ours["variant"]) == ["notail", "default"] or set(ours["variant"]) == {"default", "notail"}
    assert ours.loc[ours["variant"] == "notail", "ap"].iloc[0].startswith("0.350")
    assert len(pub) == len(wp13.PUBLISHED) and (pub["source"].str.len() > 0).all()
    assert pub.loc[pub["model"] == "Multi-PNA+EU", "f1"].tolist() == ["0.682", "0.709"]
