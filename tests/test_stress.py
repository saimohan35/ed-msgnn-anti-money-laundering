"""Stress-test driver pieces that need no GPU: tags and plan, invariants, table statistics, summaries, standardisation."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from test_edits import make_tx

from amlgnn import edits, stress


@pytest.fixture(scope="module")
def tab():
    tx, acc = make_tx()
    is_m = np.zeros(int(acc["acc"].max()) + 1, dtype=bool)
    is_m[acc["acc"].to_numpy()] = acc["is_merchant"].to_numpy(bool)
    return tx, acc, is_m


def test_tags_and_plan():
    assert stress.tag_for("mixed", 0, 0) == "b0_s0" == stress.tag_for("adjust", 0, 2)
    assert stress.tag_for("mixed", 2, 1) == "b2_s1"
    assert stress.tag_for("adjust", 4, 0) == "adjust_b4_s0"
    assert stress.variant_for("adjust_b4_s0") == "adjust_b4e0"
    plan = stress.table_plan(ops=("mixed", *edits.OPERATOR_NAMES))
    assert plan[0] == ("mixed", 0, 0)
    assert len({stress.tag_for(*p) for p in plan}) == len(plan)
    assert [p for p in plan if p[0] == "mixed"] == [("mixed", 0, 0)] + [("mixed", b, s) for s in (0, 1, 2) for b in (1, 2, 4)]
    assert len([p for p in plan if p[0] not in ("mixed",)]) == 4 * 3  # one edit seed per operator, three budgets


@pytest.mark.parametrize("op,budget", [("mixed", 1), ("mixed", 4), ("inject_intermediary", 2), ("merge_accounts", 4), ("adjust", 4)])
def test_invariants_hold_for_every_operator(tab, op, budget):
    tx, acc, is_m = tab
    ops = edits.OPERATOR_NAMES if op == "mixed" else (op,)
    for seed in range(3):
        new, log = edits.apply_edits(tx, acc, budget, seed, ops=ops)
        inv = stress.check_invariants(tx, new, log, is_m, edits.make_context(tx, acc))
        assert all(inv.values()), {k: v for k, v in inv.items() if not v}


def test_invariants_budget_zero(tab):
    tx, acc, is_m = tab
    new, log = edits.apply_edits(tx, acc, 0, 0)
    assert all(stress.check_invariants(tx, new, log, is_m).values())


def test_invariants_catch_violations(tab):
    tx, acc, is_m = tab
    new, log = edits.apply_edits(tx, acc, 2, 0)
    n0 = int((tx["split"].astype(str) != "test").sum())
    # an edit outside the test split
    bad = new.copy()
    bad.loc[5, "amount"] = bad.loc[5, "amount"] + 1.0
    assert not stress.check_invariants(tx, bad, log, is_m)["train_val_prefix_identical"]
    # a three-decimal amount on an operator-edited row
    new2, log2 = edits.apply_edits(tx, acc, 1, 0, ops=("adjust",))
    raw = int(log2["raw_rows_changed"].iloc[0][0])
    bad2 = new2.copy()
    bad2.loc[bad2["raw_row"] == raw, "amount"] = 12.345
    assert not stress.check_invariants(tx, bad2, log2, is_m)["operator_amounts_two_decimals"]
    # a new merchant-sent edge
    bad3 = new2.copy()
    r = int(np.flatnonzero((bad3["split"].astype(str) == "test").to_numpy() & (bad3["comp_id"] < 0).to_numpy())[0])
    bad3.loc[r, "src"] = int(np.flatnonzero(is_m)[0])
    assert not stress.check_invariants(tx, bad3, log2, is_m)["no_new_merchant_sender"]
    # a lost label
    bad4 = new2.copy()
    bad4.loc[bad4.index[(bad4["y"] == 1) & (bad4["split"].astype(str) == "test")][0], "y"] = 0
    assert not stress.check_invariants(tx, bad4, log2, is_m)["label_count"]
    assert n0 > 0


def test_table_stats_counts_merchant_senders_and_twins():
    tx = pd.DataFrame({
        "split": pd.Categorical(["train", "test", "test", "test", "test"], categories=["train", "val", "test"]),
        "ts_min": [1, 5, 5, 5, 9], "src": [0, 1, 1, 7, 2], "dst": [1, 2, 2, 2, 3], "pair_id": [0, 1, 1, 2, 3],
        "y": [0, 1, 0, 0, 0], "injected": [False, True, True, False, False]})
    is_m = np.zeros(8, dtype=bool)
    is_m[7] = True
    s = stress.table_stats(tx, is_m)
    assert s["n_test"] == 4 and s["n_test_laundering"] == 1 and s["merchant_sent_edges"] == 1
    assert s["twin_rows_minute"] == 2 and s["twin_rows_minute_laundering"] == 1
    assert s["twin_rows_minute_unordered"] == 2 and s["twin_rows_minute_unordered_laundering"] == 1


def test_standardise_slice_only_touches_the_tail():
    a = np.arange(12, dtype=np.float32).reshape(6, 2)
    ref = a.copy()
    stress.standardise_slice(a, {"mean": [1.0, 2.0], "std": [2.0, 4.0]}, 4)
    assert np.array_equal(a[:4], ref[:4])
    np.testing.assert_allclose(a[4:], (ref[4:] - [1.0, 2.0]) / [2.0, 4.0])


def _fake_run(root, model, tag, op, budget, eseed, ap, rec, case):
    d = root / f"wp11_{model}_sanitised_{stress.variant_for(tag)}_s0"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump({"model": model, "params": {"op": op, "budget": budget, "edit_seed": eseed}}))
    (d / "metrics.json").write_text(json.dumps({"ap": ap, "auc": 0.9, "recall@0.5%": rec, "n_test": 100, "n_pos_test": 5,
                                                "case_level": {"recall@0.5%": case, "n_cases": 4}}))


def test_summaries_and_area(tmp_path):
    runs = tmp_path / "runs"
    for model, drop in (("lgbm_all", 0.1), ("edmsgnn", 0.02)):
        _fake_run(runs, model, "b0_s0", "mixed", 0, 0, 0.5, 0.8, 0.8)
        for b in (1, 2, 4):
            for s in (0, 1):
                v = 0.5 - drop * b * (1 + 0.1 * s)
                _fake_run(runs, model, stress.tag_for("mixed", b, s), "mixed", b, s, v, 0.8 - drop * b, 0.8 - drop * b)
        _fake_run(runs, model, "adjust_b2_s0", "adjust", 2, 0, 0.45, 0.7, 0.7)
    sc = stress.collect(runs)
    assert len(sc) == 2 * (1 + 6 + 1)
    summ = stress.curve_summary(sc)
    m = summ[(summ["model"] == "edmsgnn") & (summ["op"] == "mixed")].sort_values("budget")
    assert m["budget"].tolist() == [0, 1, 2, 4] and m["n_seeds"].tolist() == [1, 2, 2, 2]
    adj = summ[(summ["model"] == "edmsgnn") & (summ["op"] == "adjust")]
    assert adj["budget"].tolist() == [0, 2]  # the shared budget-0 table starts every operator's curve
    area = stress.area_under_budget(summ)
    a = area[(area["model"] == "lgbm_all") & (area["op"] == "mixed") & (area["metric"] == "recall@0.5%")].iloc[0]
    v = np.array([0.8, 0.7, 0.6, 0.4])
    assert a["area"] == pytest.approx(float(np.sum((v[1:] + v[:-1]) / 2 * np.diff([0, 1, 2, 4]))))
    assert a["area_normalised"] == pytest.approx(a["area"] / 4) and a["retained_at_bmax"] == pytest.approx(0.5)
    paths = stress.summarise(runs, tmp_path / "none", tmp_path / "tables", tmp_path / "fig")
    assert paths["summary"].exists() and (tmp_path / "fig" / "wp11_budget_curves.png").exists()
