"""Explanations: SHAP helpers, edge-mask explainer, gate tables, rationale checks, stage_groups."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from amlgnn import evaluate as ev
from amlgnn import explain as ex
from amlgnn.models.edmsgnn import EDConfig, EDDims, EDMSGNN


# --------------------------------------------------------------------------- SHAP helpers


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"T_a": rng.normal(size=n), "B_b": rng.normal(size=n), "P_c": pd.Categorical(rng.choice(["x", "y", "z"], n))})
    y = ((X["T_a"] + 0.5 * X["B_b"] + (X["P_c"] == "x") * 1.0 + rng.normal(scale=0.5, size=n)) > 1.2).astype(int).to_numpy()
    return X, y


@pytest.mark.parametrize("kind", ["xgb", "lgbm"])
def test_tree_contribs_additive_and_match_shap(kind):
    import shap

    X, y = _toy()
    if kind == "xgb":
        import xgboost as xgb

        m = xgb.XGBClassifier(n_estimators=30, max_depth=3, tree_method="hist", enable_categorical=True, random_state=0).fit(X, y)
        ref = shap.TreeExplainer(m.get_booster()[:20]).shap_values(xgb.DMatrix(X, enable_categorical=True))
    else:
        import lightgbm as lgb

        m = lgb.LGBMClassifier(n_estimators=30, num_leaves=7, random_state=0, verbose=-1).fit(X, y)
        ref = shap.TreeExplainer(m.booster_).shap_values(X)
        ref = ref[1] if isinstance(ref, list) else ref
    n_rounds = 20 if kind == "xgb" else 30
    phi, base = ex.tree_contribs(kind, m, X, n_rounds)
    margin = ex.raw_margin(kind, m, X, n_rounds)
    assert np.abs(phi.sum(1) + base - margin).max() < 1e-4
    assert np.abs(phi - ref).max() < 1e-4


def test_numeric_view_and_row_set():
    X, y = _toy()
    Xn = ex.numeric_view(X)
    assert Xn["P_c"].isin([0.0, 1.0, 2.0]).all() and Xn.dtypes.eq(np.float32).all()
    test_rows = np.arange(100, 500)
    yy = np.zeros(600, int)
    yy[[120, 130, 450, 50]] = 1  # row 50 is outside the test rows
    r = ex.shap_row_set(test_rows, yy, 50, seed=0)
    assert len(r) == len(set(r)) and set([120, 130, 450]) <= set(r) and 50 not in r and r.min() >= 100
    assert np.array_equal(r, ex.shap_row_set(test_rows, yy, 50, seed=0))


def test_tables():
    phi = np.array([[1.0, -1.0, 0.0], [3.0, 1.0, 0.0]])
    t = ex.mean_abs_table(phi, ["T_a", "B_b", "P_c"])
    assert t["feature"].tolist() == ["T_a", "B_b", "P_c"] and t["share"].sum() == pytest.approx(1.0)
    g = ex.group_table(t)
    assert g.set_index("group").loc["T", "mean_abs_shap"] == pytest.approx(2.0)
    inj = ex.injected_shap_table({"laundering": phi, "companion": phi * 0.5}, ["T_a", "B_b", "P_c"])
    assert inj["diff_laundering_minus_companion"].iloc[0] == pytest.approx(1.0)


def test_pick_helpers():
    score = np.array([0.9, 0.8, 0.7, 0.2, 0.6, 0.1, 0.95])
    y = np.array([1, 1, 0, 1, 0, 1, 1])
    out = ex.pick_waterfall_rows(score, y, tau=0.5)
    assert out == {"tp": 0, "fp": 2, "fn": 3}  # median TP score 0.9; highest-scoring FP and FN


def _frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, int)
    y[:24] = 1
    typ = np.array(["pair"] * 8 + ["fan_out"] * 6 + ["chain"] * 6 + ["cycle"] * 4 + ["none"] * (n - 24))
    score = np.where(y == 1, rng.normal(1, 1, n), rng.normal(-1, 1, n))
    return pd.DataFrame({"row_id": np.arange(n) + 1000, "score": score, "tau": 0.0, "y": y, "typology": typ,
                         "group": np.where(y == 1, "laundering", np.where(rng.random(n) < 0.3, "companion", "backbone"))})


def test_pick_seeds_and_cases():
    f = _frame()
    s = ex.pick_seeds(f, 3, seed=0)
    pred = s["score"] >= s["tau"]
    assert len(s) <= 9 and set(s["category"]) <= {"TP", "FP", "FN"}
    assert (pred[s["category"] == "TP"] & (s["y"][s["category"] == "TP"] == 1)).all()
    assert (~pred[s["category"] == "FN"]).all() and (s["y"][s["category"] == "FN"] == 1).all()
    assert (pred[s["category"] == "FP"]).all() and (s["y"][s["category"] == "FP"] == 0).all()
    assert s.equals(ex.pick_seeds(f, 3, seed=0))
    cases = ex.pick_case_rows(f)
    assert set(cases) <= {"pair", "fan_out", "chain", "cycle", "fan_in", "mixed"}
    for t, rid in cases.items():
        r = f[f["row_id"] == rid].iloc[0]
        assert r["typology"] == t and r["y"] == 1 and r["score"] >= r["tau"]


# --------------------------------------------------------------------------- edge-mask explainer


def _model_and_batch(E=14, V=9, seed=0):
    torch.manual_seed(seed)
    cfg = EDConfig(d=16, layers=2, heads=4, dropout=0.0, streams=("flow",), surprise="gated")
    m = EDMSGNN(cfg, EDDims(p_dim=3, seed_dim=4, edge_dim=5, surp_dim=4)).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    b = {"node_p": torch.randn(V, 3, generator=g), "edge_x": torch.randn(E, 5, generator=g), "edge_dt": torch.rand(E, generator=g) * 1e5,
         "edge_index": torch.randint(0, V, (2, E), generator=g), "seed_x": torch.randn(1, 4, generator=g),
         "seed_src": torch.tensor([0]), "seed_dst": torch.tensor([1]), "edge_surp": torch.rand(E, 4, generator=g)}
    return m, b


def test_mask_hook_is_identity_and_zero_means_no_edges():
    m, b = _model_and_batch()
    base = m(b)
    assert torch.equal(m({**b, "edge_mask": torch.ones(b["edge_index"].shape[1])}), base)
    zero = m({**b, "edge_mask": torch.zeros(b["edge_index"].shape[1])})
    none = m(ex.keep_edges(b, np.zeros(b["edge_index"].shape[1], bool)))
    assert torch.allclose(zero, none, atol=1e-6)


def test_keep_edges_shapes():
    m, b = _model_and_batch()
    keep = np.arange(14) % 2 == 0
    k = ex.keep_edges(b, keep)
    assert k["edge_index"].shape == (2, 7) and k["edge_x"].shape[0] == 7 and k["edge_surp"].shape[0] == 7 and k["edge_dt"].shape[0] == 7
    assert k["node_p"].shape == b["node_p"].shape


def test_explain_seed_and_fidelity():
    m, b = _model_and_batch()
    coef = ex.ExplainCoef(steps=30)
    mask, fmask = ex.explain_seed(m, b, coef, seed=1)
    assert mask.shape == (14,) and fmask.shape == (5,) and ((mask >= 0) & (mask <= 1)).all() and ((fmask >= 0) & (fmask <= 1)).all()
    mask2, _ = ex.explain_seed(m, b, coef, seed=1)
    assert np.array_equal(mask, mask2)  # deterministic
    f = ex.fidelity(m, b, mask, 5, 1.0, np.random.default_rng(0), n_random=4)
    assert f["k"] == 5 and f["sparsity_topk"] == pytest.approx(1 - 5 / 14)
    # removing every edge == fid_plus_all_edges; keeping all edges alone reproduces the original prediction
    full = ex.fidelity(m, b, mask, 99, 1.0, np.random.default_rng(0), n_random=2)
    assert full["k"] == 14 and full["fid_minus"] == pytest.approx(0.0, abs=1e-6)
    assert full["fid_plus"] == pytest.approx(full["fid_plus_all_edges"], abs=1e-6)
    g = ex.fidelity(m, b, mask, 5, -1.0, np.random.default_rng(0), n_random=4)
    assert g["fid_plus"] == pytest.approx(-f["fid_plus"], abs=1e-6)  # orientation flips the sign


def test_explain_seed_without_edges():
    m, b = _model_and_batch()
    b0 = ex.keep_edges(b, np.zeros(14, bool))
    mask, fmask = ex.explain_seed(m, b0)
    assert mask.shape == (0,) and (fmask == 1).all()


def test_summarise_fidelity():
    rows = [{"row_id": i, "category": c, "n_edges": 20, "fid_plus": 0.1, "fid_plus_all_edges": 0.2, "rand_fid_plus": 0.0, "fid_minus": 0.0,
             "rand_fid_minus": 0.1, "sparsity_topk": 0.5, "mask_sparsity": 0.9} for i, c in enumerate(["TP", "TP", "FP", "FN"])]
    s = ex.summarise_fidelity(pd.DataFrame(rows))
    assert set(s["category"]) == {"TP", "FP", "FN", "all"}
    assert s.set_index("category").loc["all", "share_seeds_fid_plus_beats_random"] == 1.0


# --------------------------------------------------------------------------- gates, stage groups, rationales


def test_gate_tables():
    f = _frame()
    rng = np.random.default_rng(0)
    b = rng.dirichlet(np.ones(4), len(f))
    gates = pd.DataFrame(b, columns=[f"beta_{s}" for s in ex.STREAM_NAMES]).assign(row_id=f["row_id"].to_numpy())
    t = ex.gate_tables(gates, f)
    g = t["by_group"]
    assert set(g["group"]) == set(f["group"])
    assert set(t["by_typology"]["typology"]) == {"pair", "fan_out", "chain", "cycle"}
    one = g[(g["stream"] == "beta_flow") & (g["group"] == "laundering")].iloc[0]
    assert one["mean"] == pytest.approx(gates.loc[f["group"].to_numpy() == "laundering", "beta_flow"].mean())
    sums = t["joined"][[c for c in t["joined"] if c.startswith("beta_")]].sum(1)
    assert np.allclose(sums, 1.0)


def test_stage_groups(tmp_path):
    n = 40
    tx = pd.DataFrame({"row_id": np.arange(n), "split": ["val"] * 20 + ["test"] * 20, "y": [0] * 38 + [1] * 2, "injected": [False] * 34 + [True] * 6,
                       "src": np.arange(n) % 5, "comp_id": -1, "typology": "none"})
    tx.loc[n - 2:, "comp_id"] = 0
    acc = pd.DataFrame({"acc": np.arange(5), "is_merchant": [False] * 5})
    rng = np.random.default_rng(0)
    for s, lo in (("val", 0), ("test", 20)):
        pd.DataFrame({"row_id": np.arange(lo, lo + 20), "score": rng.normal(size=20).astype(np.float32)}).to_parquet(tmp_path / f"preds_{s}.parquet", index=False)
    (tmp_path / "metrics.json").write_text(json.dumps({"threshold": 0.25}))
    d = ev.stage_groups(tmp_path, tx=tx, accounts=acc)
    assert len(d) == 20 and (d["tau"] == 0.25).all()
    assert (d.loc[d["y"] == 1, "group"] == "laundering").all()
    assert (d.loc[(d["y"] == 0) & d["injected"], "group"] == "companion").all()
    assert (d.loc[~d["injected"], "group"] == "backbone").all()


def test_rationale_checks_and_sheet():
    r = pd.DataFrame({"row_id": [1, 2, 3],
                      "prompt": ["TRANSACTION: 1500.50 CNY by Card at 3:00. 4 prior transactions.", "amount 20 and 7 prior", "no numbers"],
                      "rationale": ["The amount 1500.50 is large; 4 prior and 99 flagged.", "Because 20 and 7.", "Looks odd."]})
    edges = pd.DataFrame({"seed_row_id": [1, 1], "edge_row_id": [555, 556], "src": [10, 11], "dst": [12, 99], "rank": [0, 1]})
    c = ex.rationale_checks(r, edges).set_index("row_id")
    assert c.loc[1, "numeric_supported"] == pytest.approx(2 / 3) and c.loc[2, "numeric_supported"] == 1.0 and np.isnan(c.loc[3, "numeric_supported"])
    assert c.loc[1, "has_explanation"] and c.loc[1, "edge_overlap"] == pytest.approx(0.5) and not c.loc[2, "has_explanation"]
    assert np.isnan(ex.rationale_checks(r).set_index("row_id").loc[1, "edge_overlap"])
    # list numbering is not a quoted number; an edge named by its amount counts as mentioned
    r2 = pd.DataFrame({"row_id": [5], "prompt": ["sent 222.41 CNY; 9 payments"], "rationale": ["1. It sent 222.41 CNY.\n2. 9 payments.\n3) 17 days."]})
    e2 = pd.DataFrame({"seed_row_id": [5, 5], "edge_row_id": [1, 2], "src": [70, 71], "dst": [72, 73], "rank": [0, 1], "amount": [222.41, 50.0]})
    c2 = ex.rationale_checks(r2, e2).iloc[0]
    assert c2["n_numbers"] == 3 and c2["numeric_supported"] == pytest.approx(2 / 3) and c2["edge_overlap"] == pytest.approx(0.5)
    sheet = ex.review_sheet(r, n=2)
    assert list(sheet.columns) == ["row_id", "prompt", "rationale", "supported", "relevant", "comment"] and len(sheet) == 2
