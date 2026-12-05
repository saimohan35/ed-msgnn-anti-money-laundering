"""Evaluation module: hand-computed answers on a 10-row test split (see comments for the arithmetic)."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from amlgnn import evaluate as ev

# Test rows listed in rank order (score descending); columns: score, y, injected, person, comp, typology
ROWS = [
    (0.90, 1, 1, 1, 0, "cycle"),
    (0.80, 0, 1, 1, -1, ""),
    (0.70, 0, 0, 1, -1, ""),
    (0.60, 1, 1, 0, 1, "pair"),
    (0.50, 0, 0, 1, -1, ""),
    (0.40, 0, 0, 0, -1, ""),
    (0.30, 1, 1, 1, 0, "cycle"),
    (0.20, 0, 0, 1, -1, ""),
    (0.10, 0, 1, 0, -1, ""),
    (0.05, 0, 0, 1, -1, ""),
]
# Val: scores .9 .8 .7 .6 .5 .4 with y 1 0 1 0 0 0 -> F1 is highest (0.8) at tau = 0.7
VAL = [(0.9, 1), (0.8, 0), (0.7, 1), (0.6, 0), (0.5, 0), (0.4, 0)]
KW = dict(k_fracs=(0.1, 0.4), fprs=(0.2, 0.3), cost_ratios=(0.5, 10))


def frames(perm=None):
    rows = ROWS if perm is None else [ROWS[i] for i in perm]
    test = pd.DataFrame(rows, columns=["score", "y", "injected", "person", "comp_id", "typology"])
    test["row_id"] = np.arange(100, 100 + len(test), dtype=np.int32)
    test["score"] = test["score"].astype(np.float32)
    test["src_is_merchant"] = ~test.pop("person").astype(bool)
    val = pd.DataFrame(VAL, columns=["score", "y"])
    val["row_id"] = np.arange(len(val), dtype=np.int32)
    val["score"] = val["score"].astype(np.float32)
    return val, test


@pytest.fixture(scope="module")
def m():
    val, test = frames()
    return ev.evaluate_scores(val, test, n_boot=200, seed=1, **KW)


def approx(x):
    return pytest.approx(x, abs=1e-6)


def test_ranking_metrics(m):
    # positives at ranks 1,4,7: AP = (1/1 + 2/4 + 3/7)/3 ; AUC = (7+5+3)/21
    assert m["ap"] == approx((1 + 0.5 + 3 / 7) / 3)
    assert m["auc"] == approx(15 / 21)


def test_threshold_metrics(m):
    assert m["threshold"] == approx(0.7)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 2, 2, 5)
    assert m["precision"] == approx(1 / 3) and m["recall"] == approx(1 / 3)
    assert m["f1"] == approx(1 / 3)
    assert m["f2"] == approx(5 / 15)
    assert m["mcc"] == approx(1 / 21)


def test_alert_budget(m):
    assert m["recall@10%"] == approx(1 / 3) and m["precision@10%"] == approx(1.0)  # k=1
    assert m["recall@40%"] == approx(2 / 3) and m["precision@40%"] == approx(0.5)  # k=4
    # negatives = 7; fpr after ranks 1..3 is 0, 1/7, 2/7; rank 4 (a positive) keeps fpr 2/7
    assert m["recall@fpr20%"] == approx(1 / 3)
    assert m["recall@fpr30%"] == approx(2 / 3)


def test_stages(m):
    # injected at ranks 1,2,4,7,9 : AP = (1+1+3/4+4/7+5/9)/5 ; AUC = 17/25
    assert m["stage_a"]["ap"] == approx((1 + 1 + 0.75 + 4 / 7 + 5 / 9) / 5)
    assert m["stage_a"]["auc"] == approx(17 / 25)
    # among injected, y = 1 0 1 1 0 : AUC = 4/6 ; AP = (1 + 2/3 + 3/4)/3
    assert m["stage_b"]["auc"] == approx(4 / 6)
    assert m["stage_b"]["ap"] == approx((1 + 2 / 3 + 3 / 4) / 3)


def test_person_sender_stratum(m):
    p = m["person_sender"]
    assert (p["n_test"], p["n_pos_test"]) == (7, 2)
    assert p["ap"] == approx((1 + 2 / 5) / 2)
    assert p["auc"] == approx(7 / 10)
    assert p["precision"] == approx(1 / 3) and p["recall"] == approx(1 / 2) and p["f1"] == approx(0.4)
    assert p["recall@10%"] == approx(1 / 2) and p["recall@40%"] == approx(1 / 2)  # top-4 holds one of two
    assert p["stage_a_ap"] == approx((1 + 1 + 3 / 5) / 3)
    assert p["stage_b_auc"] == approx(0.5)
    assert len(m["bootstrap"]["person_ap"]) == 2


def test_case_level(m):
    c = m["case_level"]
    assert c["n_cases"] == 2
    assert c["recall@10%"] == approx(0.5) and c["recall@40%"] == approx(1.0)
    assert c["by_typology"]["cycle"]["recall@10%"] == approx(1.0)
    assert c["by_typology"]["pair"]["recall@10%"] == approx(0.0)
    assert c["by_typology"]["pair"]["recall@40%"] == approx(1.0)


def test_cost(m):
    # ratio 0.5: val picks tau = 0.9, test then has FN=2, FP=0 -> 1.0 ; ratio 10: tau = 0.7 -> 10*2 + 2
    assert m["cost"]["0.5"]["threshold"] == approx(0.9)
    assert (m["cost"]["0.5"]["fn"], m["cost"]["0.5"]["fp"]) == (2, 0)
    assert m["cost"]["0.5"]["cost"] == approx(1.0)
    assert m["cost"]["10"]["threshold"] == approx(0.7)
    assert m["cost"]["10"]["cost"] == approx(22.0)


def test_bootstrap_shape_and_determinism(m):
    val, test = frames()
    again = ev.evaluate_scores(val, test, n_boot=200, seed=1, **KW)
    assert again["bootstrap"] == m["bootstrap"]
    assert set(m["bootstrap"]) >= {"ap", "f1", "stage_b_auc", "person_ap", "case_recall@10%"}
    lo, hi = m["bootstrap"]["ap"]
    assert lo <= hi


def test_row_order_invariance(m):
    val, test = frames(perm=np.random.default_rng(0).permutation(len(ROWS)))
    other = ev.evaluate_scores(val, test, n_boot=0, **KW)
    for k in ("ap", "auc", "f1", "recall@40%"):
        assert other[k] == approx(m[k])


def test_weighted_curves_match_sklearn():
    rng = np.random.default_rng(3)
    n = 5000
    y = rng.random(n) < 0.05
    s = np.round(rng.normal(size=n) + 1.5 * y, 1).astype(np.float32)  # many ties
    val = pd.DataFrame({"row_id": np.arange(n), "score": s, "y": y.astype(int)})
    test = pd.DataFrame({
        "row_id": np.arange(n), "score": s, "y": y.astype(int), "injected": y, "src_is_merchant": False,
        "comp_id": -1, "typology": "",
    })
    sc = ev._Scorer(val, test)
    assert sc.value("ap") == approx(average_precision_score(y, s))
    assert sc.value("auc") == approx(roc_auc_score(y, s))


def test_ties_never_use_labels():
    rid = np.arange(1000, dtype=np.int32)
    a = ev.rank_order(np.zeros(1000), rid)
    assert np.array_equal(a, ev.rank_order(np.zeros(1000), rid))  # function of (score, row_id) only
    assert not np.array_equal(a, np.arange(1000))  # hashed, not positional


def test_topk_selects_exactly_k_with_ties():
    n = 200
    test = pd.DataFrame({
        "row_id": np.arange(n), "score": np.ones(n, np.float32), "y": (np.arange(n) % 10 == 0).astype(int),
        "injected": True, "src_is_merchant": False, "comp_id": -1, "typology": "",
    })
    val = test[["row_id", "score", "y"]]
    sc = ev._Scorer(val, test, k_fracs=(0.1,))
    top = sc.order[:20]
    assert sc.value("precision@10%") == approx(test["y"].to_numpy()[top].mean())


def _toy_tx():
    n = 12
    return pd.DataFrame({
        "row_id": np.arange(n, dtype=np.int32),
        "split": ["train"] * 4 + ["val"] * 4 + ["test"] * 4,
        "y": [0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0],
        "injected": [0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0],
        "src": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        "comp_id": [-1, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1],
        "typology": ["", "", "", "", "pair", "", "", "", "self", "", "", ""],
    })


def test_score_run_validates_and_writes(tmp_path):
    tx = _toy_tx()
    acc = pd.DataFrame({"acc": [0, 1], "is_merchant": [False, True]})
    for split in ("val", "test"):
        ids = tx.loc[tx["split"] == split, "row_id"].to_numpy()
        pd.DataFrame({"row_id": ids, "score": np.linspace(0, 1, 4, dtype=np.float32)}).to_parquet(tmp_path / f"preds_{split}.parquet")
    out = ev.score_run(tmp_path, tx=tx, accounts=acc, n_boot=10)
    assert json.loads((tmp_path / "metrics.json").read_text())["n_test"] == 4
    assert out["person_sender"]["n_test"] == 2
    pd.DataFrame({"row_id": [8, 9, 10], "score": np.zeros(3, np.float32)}).to_parquet(tmp_path / "preds_test.parquet")
    with pytest.raises(ValueError, match="cover exactly"):
        ev.score_run(tmp_path, tx=tx, accounts=acc, n_boot=1)
    bad = pd.DataFrame({"row_id": [8, 9, 10, 11], "score": np.array([0, np.nan, 0, 0], np.float32)})
    bad.to_parquet(tmp_path / "preds_test.parquet")
    with pytest.raises(ValueError, match="NaN"):
        ev.score_run(tmp_path, tx=tx, accounts=acc, n_boot=1)


def test_paired_bootstrap_identical_runs_have_zero_difference(tmp_path):
    tx = _toy_tx()
    tx["y"] = [0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0]
    acc = pd.DataFrame({"acc": [0, 1], "is_merchant": [False, True]})
    dirs = []
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        for split in ("val", "test"):
            ids = tx.loc[tx["split"] == split, "row_id"].to_numpy()
            pd.DataFrame({"row_id": ids, "score": np.array([0.1, 0.9, 0.2, 0.7], np.float32)}).to_parquet(d / f"preds_{split}.parquet")
        dirs.append(d)
    r = ev.paired_bootstrap(dirs[0], dirs[1], "ap", tx=tx, accounts=acc, n_boot=50)
    assert r["diff"] == 0 and r["lo"] == 0 and r["hi"] == 0


def test_aggregate_mean_std():
    runs = pd.DataFrame({
        "dataset": "t", "model": "m", "view": "SANITISED", "variant": "v", "seed": [0, 1, 2], "ap": [0.1, 0.2, 0.3],
    })
    tab = ev.format_table(ev.aggregate(runs, ["ap"]), ["ap"])
    assert tab.loc[0, "ap"] == "0.200 ± 0.100" and tab.loc[0, "n_seeds"] == 3
    assert "0.200" in ev.to_markdown(tab) and "tabular" in ev.to_latex(tab)


# ---------------------------------------------------------------- reference checks on the real table

from amlgnn.config import REPO_ROOT  # noqa: E402

_HAVE_DATA = (REPO_ROOT / "artifacts" / "transxion" / "tx.parquet").exists()


@pytest.mark.skipif(not _HAVE_DATA, reason="artifacts/transxion not built")
def test_reference_checks_on_transxion():
    from amlgnn.data import load_accounts, load_tx

    tx = load_tx("transxion", columns=ev.TX_COLUMNS)
    merch = load_accounts("transxion").set_index("acc")["is_merchant"]
    tx["src_is_merchant"] = merch.reindex(tx["src"].to_numpy()).to_numpy(bool)
    val, test = tx[tx["split"] == "val"].copy(), tx[tx["split"] == "test"].copy()
    # score = injected
    val["score"], test["score"] = val["injected"].astype(np.float32), test["injected"].astype(np.float32)
    m = ev.evaluate_scores(val, test, n_boot=0)
    assert m["precision"] == pytest.approx(0.333, abs=1e-3) and m["recall"] == 1.0
    assert m["f1"] == pytest.approx(0.50, abs=1e-3) and m["ap"] == pytest.approx(0.333, abs=1e-3)
    # random scores
    rng = np.random.default_rng(0)
    val["score"] = rng.random(len(val)).astype(np.float32)
    test["score"] = rng.random(len(test)).astype(np.float32)
    assert ev.evaluate_scores(val, test, n_boot=0)["ap"] == pytest.approx(0.0015, abs=0.0006)
