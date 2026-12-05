"""Causal features: leakage (brute force), label independence, future independence."""

import numpy as np
import pandas as pd
import pytest

from amlgnn import data, features, sanitize

UNIT = {"SANITISED": 60, "RAW": 1}
REF = pd.Timestamp("2025-12-31")


# --------------------------------------------------------------------------- synthetic data


def synth(n: int = 1500, n_acc: int = 25, minutes: int = 3 * 1440, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Small table with many same-minute ties, repeated pairs, reciprocity and 2-hop returns."""
    rng = np.random.default_rng(seed)
    secs = np.sort(rng.integers(0, minutes * 60, n))
    src = rng.integers(0, n_acc, n)
    dst = rng.integers(0, n_acc, n)
    # add reciprocal / return structure
    for i in rng.choice(n - 1, n // 5, replace=False):
        dst[i + 1], src[i + 1] = src[i], dst[i]
    amt = np.round(np.exp(rng.normal(4, 1.5, n)), 2).clip(0.02)
    amt[::7] = amt[::7].round(0)  # repeated amounts -> tied (tk, amount) cases
    ts = pd.Timestamp("2025-01-01") + pd.to_timedelta(secs, unit="s")
    df = pd.DataFrame({
        "row_id": np.arange(n, dtype=np.int32), "raw_row": np.arange(n, dtype=np.int32),
        "ts": ts.astype("datetime64[ms]"), "ts_min": (secs // 60).astype(np.int32),
        "src": src.astype(np.int32), "dst": dst.astype(np.int32),
        "src_bank": rng.integers(0, 3, n).astype(np.int16), "dst_bank": rng.integers(0, 3, n).astype(np.int16),
        "amount_raw": amt, "amount_recv_raw": amt * 0.99, "amount": np.round(amt, 2),
        "pay_cur": pd.Categorical(rng.choice(["USD", "EUR"], n)), "recv_cur": pd.Categorical(rng.choice(["USD", "EUR"], n)),
        "fmt": pd.Categorical(rng.choice(["Card", "Cash", "Mobile"], n)),
        "y": rng.integers(0, 2, n).astype(np.int8), "injected": rng.integers(0, 2, n).astype(bool),
        "zero_fee": False, "pair_id": data.pair_ids(src, dst),
        "comp_id": -1, "typology": pd.Categorical([""] * n),
    })
    df["split"] = pd.Categorical(data.split_labels(n), categories=list(data.SPLITS))
    accounts = pd.DataFrame({
        "acc": np.arange(n_acc, dtype=np.int32), "acc_name": [f"A{i}" for i in range(n_acc)],
        "is_merchant": np.arange(n_acc) % 5 == 0, "bank": np.zeros(n_acc, np.int16),
    })
    age = rng.integers(18, 80, n_acc)
    persons = ~accounts["is_merchant"].to_numpy()
    accounts["age"] = pd.array(np.where(persons, age, 0), dtype="Int16")
    accounts.loc[~persons, "age"] = pd.NA
    accounts["education"] = pd.Categorical(np.where(persons, "hs", None))
    accounts["gender"] = pd.Categorical(np.where(persons, rng.choice(["f", "m"], n_acc), None))
    accounts["marital"] = pd.Categorical(np.where(persons, "single", None))
    accounts["occupation"] = pd.Categorical(np.where(persons, rng.choice(["a", "b", "c"], n_acc), None))
    accounts["m_type"] = pd.Categorical(np.where(~persons, rng.choice(["S", "L"], n_acc), None))
    accounts["m_capital"] = np.where(~persons, 1e6, np.nan)
    accounts["m_industry"] = pd.Categorical(np.where(~persons, rng.choice(["x", "y"], n_acc), None))
    accounts["m_status"] = pd.Categorical(np.where(~persons, "Active", None))
    accounts["m_est_date"] = pd.to_datetime(pd.Series(np.where(~persons, "2010-01-01", None)))
    accounts["m_legal_rep"] = pd.array([None] * n_acc, dtype="string")
    return df, accounts


# --------------------------------------------------------------------------- brute force


def brute_row(tx: pd.DataFrame, acc: pd.DataFrame, i: int, view: str, cohorts: features.Cohorts, groups) -> dict:
    """Independent per-row recomputation from ``tx[time_key < t]``."""
    tk_all, _ = features.time_key(tx, view)
    unit = UNIT[view]
    t = tk_all[i]
    prior = tx[tk_all < t]
    src, dst, amt = int(tx.src.iloc[i]), int(tx.dst.iloc[i]), float(tx.amount.iloc[i])
    ptk = tk_all[tk_all < t]
    day = 86_400 // unit
    out: dict[str, float] = {}
    nan = np.nan

    def events(a: int) -> pd.DataFrame:
        s = prior[prior.src == a]
        r = prior[prior.dst == a]
        return pd.concat([
            pd.DataFrame({"tk": ptk[(prior.src == a).to_numpy()], "role": 0, "cp": s.dst.to_numpy(), "amt": s.amount.to_numpy()}),
            pd.DataFrame({"tk": ptk[(prior.dst == a).to_numpy()], "role": 1, "cp": r.src.to_numpy(), "amt": r.amount.to_numpy()}),
        ], ignore_index=True)

    if "B" in groups:
        hour_now = (int(tx.ts_min.iloc[i]) // 60) % 24
        for side, a, role in (("src", src, 0), ("dst", dst, 1)):
            ev = events(a)
            n = len(ev)
            same = ev[ev.role == role]
            la = np.log1p(same.amt.to_numpy())
            mean = la.mean() if len(la) else nan
            std = la.std() if len(la) >= 2 else nan
            p = f"B_{side}_"
            out[p + "n_prior"] = n
            out[p + "n_prior_role"] = len(same)
            out[p + "amt_mean"] = mean
            out[p + "amt_std"] = std
            out[p + "amt_z"] = (np.log1p(amt) - mean) / max(std, features.STD_FLOOR) if len(la) >= 2 else nan
            out[p + "gap_log_s"] = np.log1p((t - ev.tk.max()) * unit) if n else nan
            for d in (1, 7, 30):
                w = ev[ev.tk >= t - d * day]
                out[p + f"cnt_{d}d"] = len(w)
                out[p + f"sum_{d}d_log"] = np.log1p(w.amt.sum())
            out[p + "share_sender"] = (ev.role == 0).sum() / n if n else nan
            cp_now = dst if role == 0 else src
            out[p + "new_counterparty"] = float(cp_now not in set(ev.cp))
            out[p + "n_distinct_cp"] = ev.cp.nunique()
            hrs = ((ev.tk * unit) // 3600 % 24).to_numpy()
            near = sum(((hrs - hour_now) % 24 == d) .sum() for d in (0, 1, 23))
            out[p + "hour_dev"] = 1 - near / n if n else nan
        cid = pd.Categorical(features.cohort_ids(acc), categories=cohorts.cohort_names).codes
        fcode = int(tx.fmt.cat.codes.iloc[i])
        hb = hour_now // features.HOUR_BAND
        for side, a, role in (("src", src, 0), ("dst", dst, 1)):
            c = cid[a]
            out[f"B_peer_{side}_amt_z"] = (np.log1p(amt) - cohorts.mean[c, role]) / max(cohorts.std[c, role], features.STD_FLOOR)
            out[f"B_peer_{side}_fmt_share"] = cohorts.fmt_share[c, role, fcode]
            out[f"B_peer_{side}_hour_share"] = cohorts.hour_share[c, role, hb]

    pair = prior[prior.pair_id == tx.pair_id.iloc[i]]
    if "R" in groups:
        n = len(pair)
        out["R_n_prior_pair"] = n
        if n:
            ptk_pair = ptk[(prior.pair_id == tx.pair_id.iloc[i]).to_numpy()]
            last_t = ptk_pair.max()
            lastset = pair[ptk_pair == last_t]
            # latest time key; ties broken by (amount, direction) content only
            lastset = lastset.assign(f=(lastset.src <= lastset.dst).astype(float)).sort_values(["amount", "f"])
            last = lastset.iloc[-1]
            fwd = float(src <= dst)
            out["R_gap_log_s"] = np.log1p((t - last_t) * unit)
            out["R_ratio_last"] = np.log((amt + features.AMT_EPS) / (last.amount + features.AMT_EPS))
            out["R_ratio_median"] = np.log((amt + features.AMT_EPS) / (pair.amount.median() + features.AMT_EPS))
            f_all = (pair.src <= pair.dst).astype(float)
            out["R_share_same_dir"] = (f_all == fwd).mean()
            out["R_dir_flip"] = float(last.f != fwd)
        else:
            for k in ("gap_log_s", "ratio_last", "ratio_median", "share_same_dir", "dir_flip"):
                out["R_" + k] = nan

    if "G" in groups:
        for d in (1, 7):
            w = prior[(ptk >= t - d * day)]
            out[f"G_src_outdeg_{d}d"] = w[w.src == src].dst.nunique()
            out[f"G_dst_indeg_{d}d"] = w[w.dst == dst].src.nunique()
        w1 = prior[ptk >= t - day]
        out["G_src_passthru_1d_lratio"] = np.log1p(w1[w1.dst == src].amount.sum() / max(amt, features.AMT_EPS))
        out["G_dst_out_1d_lratio"] = np.log1p(w1[w1.src == dst].amount.sum() / max(amt, features.AMT_EPS))
        out["G_reciprocal"] = float(((prior.src == dst) & (prior.dst == src)).any())
        w7 = prior[ptk >= t - 7 * day]
        w7tk = ptk[ptk >= t - 7 * day]
        hop = 0.0
        for _, e1 in w7[w7.src == dst].assign(tk=w7tk[(w7.src == dst).to_numpy()]).iterrows():
            e2 = prior[(prior.src == e1.dst) & (prior.dst == src)]
            e2tk = ptk[((prior.src == e1.dst) & (prior.dst == src)).to_numpy()]
            if ((e2tk > e1.tk)).any():
                hop = 1.0
                break
        out["G_twohop_return_7d"] = hop
    return out


def compare(feat: pd.DataFrame, tx, acc, rows, view, cohorts, groups) -> None:
    for i in rows:
        exp = brute_row(tx, acc, int(i), view, cohorts, groups)
        got = feat.iloc[int(i)]
        for k, v in exp.items():
            g = float(got[k])
            if np.isnan(v):
                assert np.isnan(g), (i, k, g, v)
            else:
                assert g == pytest.approx(v, rel=2e-4, abs=2e-4), (i, k, g, v)


# --------------------------------------------------------------------------- tests (synthetic)


@pytest.fixture(scope="module", params=["SANITISED", "RAW"])
def synth_setup(request):
    view = request.param
    tx, acc = synth()
    cohorts = features.fit_cohorts(tx, acc, view)
    feat = features.compute(tx, acc, view, features.DEFAULT_GROUPS, cohorts, ref_date=REF)
    return view, tx, acc, cohorts, feat


def test_leakage_brute_force_synthetic(synth_setup):
    view, tx, acc, cohorts, feat = synth_setup
    rows = np.random.default_rng(1).choice(len(tx), 250, replace=False)
    compare(feat, tx, acc, rows, view, cohorts, features.DEFAULT_GROUPS)


def test_label_independence(synth_setup):
    view, tx, acc, cohorts, feat = synth_setup
    rng = np.random.default_rng(2)
    shuf = tx.copy()
    shuf["y"] = rng.permutation(shuf["y"].to_numpy())
    shuf["injected"] = rng.permutation(shuf["injected"].to_numpy())
    shuf["comp_id"] = rng.integers(0, 5, len(shuf))
    f2 = features.compute(shuf, acc, view, features.DEFAULT_GROUPS, cohorts, ref_date=REF)
    pd.testing.assert_frame_equal(feat, f2)
    # and the builder does not even need the label columns
    f3 = features.compute(tx.drop(columns=["y", "injected", "comp_id", "typology"]), acc, view,
                          features.DEFAULT_GROUPS, cohorts, ref_date=REF)
    pd.testing.assert_frame_equal(feat, f3)


def test_future_independence(synth_setup):
    view, tx, acc, cohorts, feat = synth_setup
    for cut in (1, 37, 600, 1100):
        f = features.compute(tx.iloc[:cut].copy(), acc, view, features.DEFAULT_GROUPS, cohorts, ref_date=REF)
        pd.testing.assert_frame_equal(f, feat.iloc[:cut].reset_index(drop=True))


def test_same_minute_events_invisible():
    tx, acc = synth(n=400, n_acc=4, minutes=30)  # heavy ties
    f = features.compute(tx, acc, "SANITISED", ("R", "G", "B"), features.fit_cohorts(tx, acc, "SANITISED"), ref_date=REF)
    first_minute = tx.ts_min.to_numpy() == tx.ts_min.iloc[0]
    assert (f.loc[first_minute, "R_n_prior_pair"] == 0).all()
    assert (f.loc[first_minute, "B_src_n_prior"] == 0).all()
    assert (f.loc[first_minute, "G_reciprocal"] == 0).all()


def test_burst_group_off_by_default_and_counts_ties():
    tx, acc = synth(n=300, n_acc=4, minutes=20)
    cohorts = features.fit_cohorts(tx, acc, "SANITISED")
    base = features.compute(tx, acc, "SANITISED", cohorts=cohorts, ref_date=REF)
    assert not any(c.startswith("X_") for c in base.columns)
    x = features.compute(tx, acc, "SANITISED", ("X",), ref_date=REF)
    i = 10
    same = (tx.ts_min == tx.ts_min.iloc[i]) & (tx.pair_id == tx.pair_id.iloc[i])
    assert x["X_burst_pair"].iloc[i] == same.sum() - 1


def test_sanitised_columns_clean(synth_setup):
    view, _, _, _, feat = synth_setup
    names = [c for c in feat.columns if c != "row_id"]
    if view == "SANITISED":
        sanitize.assert_clean(names)
    else:
        assert "T_fee_ratio" in names


# --------------------------------------------------------------------------- tests (real artifacts)

ART = data.artifacts_dir("transxion")
needs_feat = pytest.mark.skipif(not (ART / "feat_SANITISED.parquet").exists(),
                                reason="run `python -m amlgnn.features` first")


@needs_feat
def test_leakage_brute_force_real():
    tx = data.load_tx("transxion")
    acc = data.load_accounts("transxion")
    feat = pd.read_parquet(ART / "feat_SANITISED.parquet")
    assert len(feat) == len(tx) and (feat.row_id.to_numpy() == tx.row_id.to_numpy()).all()
    cohorts = features.fit_cohorts(tx, acc, "SANITISED")
    rows = np.random.default_rng(0).choice(len(tx), 200, replace=False)
    compare(feat, tx, acc, rows, "SANITISED", cohorts, features.DEFAULT_GROUPS)
    sanitize.assert_clean([c for c in feat.columns if c != "row_id"])
