"""Edit operators of the stress test: conservation, labels, test-only, no new artefacts, budget 0."""

import numpy as np
import pandas as pd
import pytest

from amlgnn import data, edits

N, N_ACC, N_MERCH = 3000, 60, 8  # accounts 52..59 are merchants
COMPONENTS = {  # edges as (src, dst); accounts below 52 are persons
    "chain": [(1, 2), (2, 3), (3, 4), (4, 5)],
    "fan_out": [(10, 11), (10, 12), (10, 13)],
    "pair": [(20, 21), (21, 20), (20, 21)],
    "cycle": [(30, 31), (31, 32), (32, 30), (30, 31)],
    "to_merchant": [(40, 41), (41, 55), (41, 56)],
}


def make_tx(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    secs = np.sort(rng.integers(0, 20 * 86400, N))
    src = rng.integers(0, N_ACC - N_MERCH, N)  # merchants only ever receive
    dst = rng.integers(0, N_ACC, N)
    dst = np.where(dst == src, (dst + 1) % N_ACC, dst)
    y = np.zeros(N, dtype=np.int8)
    n_val_end = int(N * 0.8)
    slots = iter(rng.choice(np.arange(n_val_end + 5, N - 5), 60, replace=False))
    for edges in COMPONENTS.values():
        for s, d in edges:
            i = next(slots)
            src[i], dst[i], y[i] = s, d, 1
    # one extra laundering edge of the chain component inside train (must stay untouched)
    src[100], dst[100], y[100] = 5, 6, 1
    amount_raw = np.round(np.exp(rng.normal(4, 1, N)), 4)
    amount_raw[y == 1] = np.round(amount_raw[y == 1] + 0.0001, 4)
    comp_id, typ = data.laundering_components(src.astype(np.int32), dst.astype(np.int32), y)
    typology = np.where(comp_id >= 0, np.asarray(typ + [""], dtype=object)[np.maximum(comp_id, 0)], "")
    ts = (pd.Timestamp("2025-01-01") + pd.to_timedelta(secs, unit="s")).astype("datetime64[s]")
    df = pd.DataFrame({
        "row_id": np.arange(N, dtype=np.int32), "raw_row": np.arange(N, dtype=np.int32), "ts": ts,
        "ts_min": (secs // 60).astype(np.int32), "src": src.astype(np.int32), "dst": dst.astype(np.int32),
        "src_bank": (src % 3).astype(np.int16), "dst_bank": (dst % 3).astype(np.int16),
        "amount_raw": amount_raw, "amount_recv_raw": amount_raw * 0.99, "amount": np.round(amount_raw, 2),
        "pay_cur": pd.Categorical(rng.choice(["USD", "EUR"], N)),
        "recv_cur": pd.Categorical(rng.choice(["USD", "EUR"], N)),
        "fmt": pd.Categorical(rng.choice(["Card", "Cash"], N)),
        "y": y, "injected": y == 1, "zero_fee": False,
        "split": pd.Categorical(data.split_labels(N), categories=list(data.SPLITS)),
        "pair_id": data.pair_ids(src, dst), "comp_id": comp_id,
        "typology": pd.Categorical(typology, categories=["", *data.TYPOLOGIES]),
    })
    acc = pd.DataFrame({"acc": np.arange(N_ACC, dtype=np.int32), "is_merchant": np.arange(N_ACC) >= N_ACC - N_MERCH,
                        "bank": (np.arange(N_ACC) % 3).astype(np.int16)})
    return df, acc


@pytest.fixture(scope="module")
def setup():
    tx, acc = make_tx()
    return tx, acc, edits.make_context(tx, acc)


def decimals_ok(x: pd.Series) -> bool:
    return bool((np.round(x, 2) == x).all())


def test_budget_zero_is_identical(setup):
    tx, acc, _ = setup
    out, log = edits.apply_edits(tx, acc, budget=0, seed=0)
    pd.testing.assert_frame_equal(out, tx)
    assert len(log) == 0


def test_deterministic_and_seed_dependent(setup):
    tx, acc, _ = setup
    a, la = edits.apply_edits(tx, acc, 2, seed=3)
    b, lb = edits.apply_edits(tx, acc, 2, seed=3)
    c, _ = edits.apply_edits(tx, acc, 2, seed=4)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(la, lb)
    assert not (len(a) == len(c) and (a["src"].to_numpy() == c["src"].to_numpy()).all()
                and (a["dst"].to_numpy() == c["dst"].to_numpy()).all())


def test_inject_intermediary_flow_conservation(setup):
    tx, acc, ctx = setup
    comp = int(tx.loc[(tx["split"] == "test") & (tx["y"] == 1), "comp_id"].iloc[0])
    comp_accs = set(edits._component_accounts(tx, comp).tolist())
    for seed in range(20):
        out, entry = edits.inject_intermediary(tx, comp, ctx, np.random.default_rng(seed))
        d = entry["details"]
        ch, ad = entry["raw_rows_changed"][0], entry["raw_rows_added"][0]
        first = out[out["raw_row"] == ch].iloc[0]
        second = out[out["raw_row"] == ad].iloc[0]
        orig = tx[tx["raw_row"] == ch].iloc[0]
        assert len(out) == len(tx) + 1
        assert (first["src"], first["dst"]) == (d["u"], d["w"]) and (second["src"], second["dst"]) == (d["w"], d["v"])
        assert (orig["src"], orig["dst"]) == (d["u"], d["v"])
        assert first["ts"] == orig["ts"] and first["amount"] == round(orig["amount"], 2)
        assert 0 <= first["amount"] - second["amount"] <= 0.02 * first["amount"] + 0.01
        dt = (second["ts"] - first["ts"]).total_seconds()
        assert 600 <= dt <= 6 * 3600 or second["ts"] == ctx.t_hi
        assert ctx.t_lo <= second["ts"] <= ctx.t_hi
        assert d["w"] not in comp_accs and d["w"] in ctx.pool and not ctx.is_merchant[d["w"]]
        assert first["y"] == second["y"] == 1 and first["injected"] and second["injected"]
        assert decimals_ok(out.loc[out["raw_row"].isin([ch, ad]), "amount"])
        assert second["comp_id"] == first["comp_id"] and second["split"] == "test"


def test_split_account_moves_half_to_person(setup):
    tx, acc, ctx = setup
    comp = int(tx.loc[(tx["src"] == 10) & (tx["y"] == 1), "comp_id"].iloc[0])  # fan-out hub 10
    for seed in range(10):
        res = edits.split_account(tx, comp, ctx, np.random.default_rng(seed))
        out, entry = res
        d = entry["details"]
        assert len(out) == len(tx) and out["y"].sum() == tx["y"].sum()
        assert len(entry["raw_rows_changed"]) == d["n_moved"] == d["n_edges"] // 2 >= 1
        assert not ctx.is_merchant[d["mule"]] and d["mule"] in ctx.pool
        moved = out.set_index("raw_row").loc[entry["raw_rows_changed"]]
        orig = tx.set_index("raw_row").loc[entry["raw_rows_changed"]]
        assert ((orig["src"] == d["u"]) | (orig["dst"] == d["u"])).all()
        assert ((moved["src"] == d["mule"]) | (moved["dst"] == d["mule"])).all()
        assert (moved["amount"] == orig["amount"]).all()


def test_merge_accounts_drops_self_loops_and_keeps_roles(setup):
    tx, acc, ctx = setup
    comp = int(tx.loc[(tx["src"] == 20) & (tx["y"] == 1), "comp_id"].iloc[0])  # pair: only 2 accounts
    assert edits.merge_accounts(tx, comp, ctx, np.random.default_rng(0)) is None
    comp = int(tx.loc[(tx["src"] == 30) & (tx["y"] == 1), "comp_id"].iloc[0])  # cycle with 3 accounts
    out, entry = edits.merge_accounts(tx, comp, ctx, np.random.default_rng(0))
    d = entry["details"]
    dropped = entry["raw_rows_dropped"]
    assert len(out) == len(tx) - len(dropped) and len(dropped) >= 1
    assert not out["raw_row"].isin(dropped).any()
    assert (out["src"] != out["dst"]).all() or (tx["src"] == tx["dst"]).any()
    assert out["y"].sum() == tx["y"].sum() - len(dropped)
    assert ctx.is_merchant[d["x"]] == ctx.is_merchant[d["z"]]
    comp_rows = out[(out["comp_id"] == comp) & (out["split"] == "test")]
    assert d["x"] not in set(comp_rows["src"]) | set(comp_rows["dst"])


def test_merge_never_creates_merchant_sender(setup):
    tx, acc, ctx = setup
    comp = int(tx.loc[(tx["src"] == 40) & (tx["y"] == 1), "comp_id"].iloc[0])  # 40->41, 41->55, 41->56
    for seed in range(30):
        res = edits.merge_accounts(tx, comp, ctx, np.random.default_rng(seed))
        if res is None:
            continue
        out, _ = res
        assert not ctx.is_merchant[out["src"].to_numpy()].any()


def test_adjust_bounds(setup):
    tx, acc, ctx = setup
    comp = int(tx.loc[(tx["src"] == 1) & (tx["y"] == 1), "comp_id"].iloc[0])
    for seed in range(30):
        out, entry = edits.adjust(tx, comp, ctx, np.random.default_rng(seed))
        d = entry["details"]
        rr = entry["raw_rows_changed"][0]
        o, n = tx[tx["raw_row"] == rr].iloc[0], out[out["raw_row"] == rr].iloc[0]
        assert 0.8 * d["amount"] - 0.01 <= n["amount"] <= 1.2 * d["amount"] + 0.01
        assert abs((n["ts"] - o["ts"]).total_seconds()) <= 6 * 3600
        assert ctx.t_lo <= n["ts"] <= ctx.t_hi
        assert decimals_ok(out.loc[out["raw_row"] == rr, "amount"]) and n["amount"] == n["amount_raw"]


@pytest.mark.parametrize("budget", [1, 2, 4])
def test_apply_edits_invariants(setup, budget):
    tx, acc, ctx = setup
    out, log = edits.apply_edits(tx, acc, budget, seed=1)
    # canonical table properties
    assert (out["row_id"].to_numpy() == np.arange(len(out))).all()
    assert (np.lexsort((out["raw_row"].to_numpy(), out["ts"].to_numpy())) == np.arange(len(out))).all()
    assert out["raw_row"].is_unique
    assert list(out.columns) == list(tx.columns) and (out.dtypes == tx.dtypes).all()
    # splits stay contiguous with the same boundaries for non-test rows
    sp = out["split"].cat.codes.to_numpy()
    assert (np.diff(sp) >= 0).all()
    for s in ("train", "val"):
        pd.testing.assert_frame_equal(
            tx[tx["split"] == s].drop(columns=["row_id", "pair_id"]).reset_index(drop=True),
            out[out["split"] == s].drop(columns=["row_id", "pair_id"]).reset_index(drop=True))
    # nothing outside the original test laundering rows changed or appeared
    touched = set(sum(log["raw_rows_changed"], [])) | set(sum(log["raw_rows_added"], [])) | set(sum(log["raw_rows_dropped"], []))
    base = tx.set_index("raw_row")
    new = out.set_index("raw_row")
    assert set(base.index) - set(new.index) == set(sum(log["raw_rows_dropped"], []))
    same = sorted((set(base.index) & set(new.index)) - touched)
    cols = [c for c in tx.columns if c not in ("row_id", "pair_id", "ts_min")]
    cols = [c for c in cols if c != "raw_row"]
    pd.testing.assert_frame_equal(base.loc[same, cols], new.loc[same, cols], check_index_type=False)
    t_all = base.loc[sorted(touched & set(base.index))]
    assert (t_all["split"] == "test").all() and (t_all["y"] == 1).all()
    added = new.loc[sorted(set(new.index) - set(base.index))]
    assert (added["split"] == "test").all() and (added["y"] == 1).all() and added["injected"].all()
    # test-split time range unchanged, ts_min consistent with ts
    te = tx[tx["split"] == "test"]["ts"]
    oe = out[out["split"] == "test"]["ts"]
    assert oe.min() >= te.min() and oe.max() <= te.max()
    t0 = pd.Timestamp(tx["ts"].iloc[0]).floor("min") - pd.Timedelta(minutes=int(tx["ts_min"].iloc[0]))
    assert (out["ts_min"].to_numpy() == ((out["ts"] - t0).dt.total_seconds() // 60).to_numpy()).all()
    # labels: positives change only by dropped merge self-loops plus added legs
    n_drop, n_add = len(sum(log["raw_rows_dropped"], [])), len(sum(log["raw_rows_added"], []))
    assert out["y"].sum() == tx["y"].sum() + n_add - n_drop
    # number of edits is budget per test component (an op is always applicable here)
    n_comp = tx.loc[(tx["split"] == "test") & (tx["y"] == 1), "comp_id"].nunique()
    assert (log["op"] != "none").sum() == n_comp * budget


def test_no_forbidden_artefacts(setup):
    tx, acc, ctx = setup
    out, log = edits.apply_edits(tx, acc, 4, seed=2)
    raw_new = set(out["raw_row"]) - set(tx["raw_row"])
    changed = set(sum(log["raw_rows_changed"], [])) | raw_new
    e = out[out["raw_row"].isin(changed)]
    assert e["injected"].all() and (e["y"] == 1).all()
    assert not ctx.is_merchant[e["src"].to_numpy()].any()  # no merchant-sent edge among edited rows
    # merchant-sent edge count over the whole table is unchanged
    assert ctx.is_merchant[out["src"].to_numpy()].sum() == ctx.is_merchant[tx["src"].to_numpy()].sum()
    # amounts of rows whose amount the operators set have at most 2 decimals and no fee gap
    amt = out[out["raw_row"].isin(raw_new)]
    assert decimals_ok(amt["amount"]) and (amt["amount_raw"] == amt["amount"]).all()
    # pair ids consistent with the new endpoints
    assert (out.groupby("pair_id").apply(lambda g: len(set(map(frozenset, zip(g["src"], g["dst"])))), include_groups=False) == 1).all()


def test_single_operator_runs_only_that_operator(setup):
    tx, acc, _ = setup
    _, log = edits.apply_edits(tx, acc, 2, seed=0, ops=("adjust",))
    assert set(log["op"]) == {"adjust"}
    with pytest.raises(ValueError):
        edits.apply_edits(tx, acc, 1, seed=0, ops=("nope",))


def test_raw_rows_stay_unique_and_untouched_rows_identical(setup):
    """New rows are numbered above the full table's maximum (operators see only the component slice)."""
    tx, acc, _ = setup
    for seed in range(3):
        out, _ = edits.apply_edits(tx, acc, 4, seed=seed, ops=("inject_intermediary",))
        assert out["raw_row"].is_unique
        assert out["raw_row"].max() >= tx["raw_row"].max() + 1
        base = tx[tx["comp_id"] < 0].set_index("raw_row").drop(columns=["row_id", "ts_min", "pair_id"])
        same = out.set_index("raw_row").loc[base.index].drop(columns=["row_id", "ts_min", "pair_id"])
        pd.testing.assert_frame_equal(base, same)


@pytest.mark.parametrize("seed", range(8))
def test_new_raw_row_ids_never_reused(setup, seed):
    """A row added by inject_intermediary and later dropped by a merge must not lend its raw_row to a later new row."""
    tx, acc, _ = setup
    _, log = edits.apply_edits(tx, acc, 4, seed=seed, ops=("inject_intermediary", "merge_accounts"))
    added = [int(r) for rows in log["raw_rows_added"] for r in rows]
    assert len(added) == len(set(added))
    assert not set(added) & set(tx["raw_row"].astype(int))
