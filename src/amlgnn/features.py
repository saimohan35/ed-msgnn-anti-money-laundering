"""Causal tabular features.

Every feature of transaction ``e`` uses only transactions whose time key is
strictly smaller than ``e``'s. The time key is ``ts_min`` in the
SANITISED view and ``ts`` (seconds) in RAW. Same-key transactions are invisible
to each other, and order *within* a time key is never used (``row_id`` is a key,
not a feature); "last event" quantities break ties by content (amount,
direction), not by row order.

Groups (column prefix = group letter): ``T`` transaction, ``P`` profile,
``B`` behaviour deviation (incl. ``B_peer_*`` cohort features), ``R``
relationship, ``G`` graph statistics, ``X`` burst (off by default; the only
group that looks at same-key transactions).

Neither ``y`` nor ``injected`` is read here. Peer-group statistics are fitted on
the train split only (``fit_cohorts``) and are label-free; for train rows they
therefore include later train transactions (static statistic).

Everything is vectorised with grouped cumulative sums and ``searchsorted`` on
``group * BIG + time_key`` keys.

Run: ``uv run python -m amlgnn.features --dataset transxion --view SANITISED``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from amlgnn import sanitize
from amlgnn.data import artifacts_dir, load_accounts, load_tx

DEFAULT_GROUPS = ("T", "P", "B", "R", "G")
ALL_GROUPS = ("T", "P", "B", "R", "G", "X")
BIG = np.int64(1) << 32
DAY_S = 86_400
AGE_BANDS = (25, 35, 50)  # <=25, 26-35, 36-50, 51+
HOUR_BAND = 4  # hours per band for the cohort hour share
STD_FLOOR = 0.1  # floor on the std of log1p(amount) in z-scores
AMT_EPS = 0.01


# --------------------------------------------------------------------------- helpers


def time_key(tx: pd.DataFrame, view: str) -> tuple[np.ndarray, int]:
    """Return (time key as int64, seconds per key unit)."""
    if view == "SANITISED":
        return tx["ts_min"].to_numpy(np.int64), 60
    if view == "RAW":
        secs = (tx["ts"] - tx["ts"].iloc[0].floor("D")).dt.total_seconds().to_numpy(np.int64)
        return secs, 1
    raise ValueError(f"unknown view {view!r}")


class GroupIndex:
    """Events sorted by ``(group, time key)`` with prefix sums for window queries."""

    def __init__(self, group: np.ndarray, tk: np.ndarray, **values: np.ndarray):
        group = group.astype(np.int64)
        tk = tk.astype(np.int64)
        self.order = np.lexsort((tk, group))
        self.keys = group[self.order] * BIG + tk[self.order]
        self.sorted = {k: v[self.order] for k, v in values.items()}
        self.cum = {k: np.concatenate([[0.0], np.cumsum(v[self.order], dtype=np.float64)])
                    for k, v in values.items()}

    def first(self, g: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.keys, g.astype(np.int64) * BIG, side="left")

    def before(self, g: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Index of the first event of group g with time key >= t (strictly-before bound)."""
        return np.searchsorted(self.keys, g.astype(np.int64) * BIG + np.maximum(t, 0), side="left")

    def lo_window(self, g: np.ndarray, t: np.ndarray, w: int) -> np.ndarray:
        return self.before(g, t - w)

    def sum(self, name: str, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        c = self.cum[name]
        return c[hi] - c[lo]


def window_distinct(group: np.ndarray, cp: np.ndarray, tk: np.ndarray, q_group: np.ndarray,
                    q_t: np.ndarray, w: int) -> np.ndarray:
    """Distinct counterparties of ``q_group`` among events with time key in ``[q_t - w, q_t)``.

    An event time ``u`` (unique per ``(group, cp)``) counts for a query at ``t`` iff
    ``t - w <= u < t`` and the previous distinct time ``p`` of the same (group, cp) has
    ``p < t - w``; that is ``t in (max(u, p + w), u + w]``. Count intervals by prefix sums.
    """
    code = group.astype(np.int64) * (int(cp.max()) + 1) + cp.astype(np.int64)
    order = np.lexsort((tk, code))
    code_s, tk_s, grp_s = code[order], tk[order].astype(np.int64), group[order].astype(np.int64)
    keep = np.ones(len(order), dtype=bool)
    keep[1:] = (code_s[1:] != code_s[:-1]) | (tk_s[1:] != tk_s[:-1])
    code_s, tk_s, grp_s = code_s[keep], tk_s[keep], grp_s[keep]
    prev = np.full(len(tk_s), -(10 ** 12), dtype=np.int64)
    same = code_s[1:] == code_s[:-1]
    prev[1:][same] = tk_s[:-1][same]
    lo_t = np.maximum(tk_s, prev + w)
    hi_t = tk_s + w
    ok = lo_t < hi_t
    lkeys = np.sort(grp_s[ok] * BIG + lo_t[ok])
    rkeys = np.sort(grp_s[ok] * BIG + hi_t[ok])
    qk = q_group.astype(np.int64) * BIG + q_t.astype(np.int64)
    gk = q_group.astype(np.int64) * BIG
    n_l = np.searchsorted(lkeys, qk, side="left") - np.searchsorted(lkeys, gk, side="left")
    n_r = np.searchsorted(rkeys, qk, side="left") - np.searchsorted(rkeys, gk, side="left")
    return (n_l - n_r).astype(np.float64)


# --------------------------------------------------------------------------- cohorts


def cohort_ids(accounts: pd.DataFrame) -> pd.Series:
    """Cohort label per account: occupation x age band (persons), industry x type (merchants)."""
    band = pd.cut(accounts["age"].astype("float64"), [-np.inf, *AGE_BANDS, np.inf],
                  labels=["<=25", "26-35", "36-50", "51+"]).astype(str)
    person = "p|" + accounts["occupation"].astype(str) + "|" + band
    merch = "m|" + accounts["m_industry"].astype(str) + "|" + accounts["m_type"].astype(str)
    return pd.Series(np.where(accounts["is_merchant"], merch, person), index=accounts.index)


@dataclass
class Cohorts:
    """Train-only peer-group statistics (label-free)."""

    cohort_names: list[str]
    mean: np.ndarray  # [cohort, role]
    std: np.ndarray  # [cohort, role]
    fmt_share: np.ndarray  # [cohort, role, fmt]
    hour_share: np.ndarray  # [cohort, role, hour band]
    fmt_categories: list[str]

    def to_json(self) -> dict:
        return {"cohorts": len(self.cohort_names), "fmt_categories": self.fmt_categories,
                "fitted_on": "train split only, no labels"}


def fit_cohorts(tx: pd.DataFrame, accounts: pd.DataFrame, view: str) -> Cohorts:
    """Fit peer-group statistics on the train split only."""
    cid = cohort_ids(accounts)
    names = sorted(cid.unique())
    c_of_acc = pd.Categorical(cid, categories=names).codes.astype(np.int64)
    tr = tx[tx["split"] == "train"]
    fmt_cats = list(tx["fmt"].cat.categories)
    fmt_code = tr["fmt"].cat.codes.to_numpy(np.int64)
    hb = hour_of_day(tr, view) // HOUR_BAND
    la = np.log1p(tr["amount"].to_numpy(np.float64))
    nc, nf, nh = len(names), len(fmt_cats), 24 // HOUR_BAND
    mean = np.zeros((nc, 2)); std = np.zeros((nc, 2))
    fs = np.zeros((nc, 2, nf)); hs = np.zeros((nc, 2, nh))
    for role, acc in ((0, tr["src"].to_numpy()), (1, tr["dst"].to_numpy())):
        c = c_of_acc[acc]
        n = np.bincount(c, minlength=nc).astype(np.float64)
        s1 = np.bincount(c, weights=la, minlength=nc)
        s2 = np.bincount(c, weights=la * la, minlength=nc)
        m = np.divide(s1, n, out=np.zeros(nc), where=n > 0)
        mean[:, role] = m
        std[:, role] = np.sqrt(np.maximum(np.divide(s2, n, out=np.zeros(nc), where=n > 0) - m * m, 0))
        for f in range(nf):
            fs[:, role, f] = np.divide(np.bincount(c[fmt_code == f], minlength=nc), n, out=np.zeros(nc), where=n > 0)
        for h in range(nh):
            hs[:, role, h] = np.divide(np.bincount(c[hb == h], minlength=nc), n, out=np.zeros(nc), where=n > 0)
    return Cohorts(names, mean, std, fs, hs, fmt_cats)


def hour_of_day(tx: pd.DataFrame, view: str) -> np.ndarray:
    if view == "SANITISED":
        return ((tx["ts_min"].to_numpy(np.int64) // 60) % 24).astype(np.int64)
    return tx["ts"].dt.hour.to_numpy(np.int64)


# --------------------------------------------------------------------------- groups


def has_profile_columns(accounts: pd.DataFrame) -> bool:
    """True for TransXion-style account tables (profiles present); False for AMLWorld."""
    return "occupation" in accounts.columns


def fit_currency_stats(tx: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per payment currency mean and std of ``log1p(amount)`` on the train split (label-free).

    A currency with fewer than two train rows keeps mean 0 / std 1; the std is floored at ``STD_FLOOR``
    (amounts of near-zero currencies such as Bitcoin are rounded to 2 decimals in ``tx``).
    """
    la = np.log1p(tx["amount"].to_numpy(np.float64))
    code = tx["pay_cur"].cat.codes.to_numpy(np.int64)
    nc = len(tx["pay_cur"].cat.categories)
    tr = (tx["split"] == "train").to_numpy()
    n = np.bincount(code[tr], minlength=nc).astype(np.float64)
    s1 = np.bincount(code[tr], weights=la[tr], minlength=nc)
    s2 = np.bincount(code[tr], weights=la[tr] ** 2, minlength=nc)
    mu = np.divide(s1, n, out=np.zeros(nc), where=n > 0)
    sd = np.sqrt(np.maximum(np.divide(s2, n, out=np.zeros(nc), where=n > 0) - mu * mu, 0))
    mu[n < 2], sd[n < 2] = 0.0, 1.0
    return mu, np.maximum(sd, STD_FLOOR)


def currency_standardised_log_amount(tx: pd.DataFrame, stats: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """``log1p(amount)`` standardised within payment currency (``stats`` from :func:`fit_currency_stats`)."""
    mu, sd = stats if stats is not None else fit_currency_stats(tx)
    code = tx["pay_cur"].cat.codes.to_numpy(np.int64)
    return (np.log1p(tx["amount"].to_numpy(np.float64)) - mu[code]) / sd[code]


def group_T(tx: pd.DataFrame, accounts: pd.DataFrame, view: str, cur_stats: tuple[np.ndarray, np.ndarray] | None = None) -> pd.DataFrame:
    hour = hour_of_day(tx, view) + (tx["ts_min"].to_numpy() % 60) / 60.0
    dow = (tx["ts_min"].to_numpy(np.int64) // 1440 + _start_dow(tx)) % 7
    profiles = has_profile_columns(accounts)
    out = {
        "T_log_amount": np.log1p(tx["amount"].to_numpy(np.float64)) if profiles else currency_standardised_log_amount(tx, cur_stats),
        "T_hour_sin": np.sin(2 * np.pi * hour / 24), "T_hour_cos": np.cos(2 * np.pi * hour / 24),
        "T_dow_sin": np.sin(2 * np.pi * dow / 7), "T_dow_cos": np.cos(2 * np.pi * dow / 7),
        "T_same_bank": (tx["src_bank"].to_numpy() == tx["dst_bank"].to_numpy()).astype(np.float64),
    }
    if profiles:
        is_m = accounts["is_merchant"].to_numpy()
        out["T_src_is_merchant"] = is_m[tx["src"].to_numpy()].astype(np.float64)
        out["T_dst_is_merchant"] = is_m[tx["dst"].to_numpy()].astype(np.float64)
    out["T_cross_currency"] = (tx["pay_cur"].astype(str).to_numpy() != tx["recv_cur"].astype(str).to_numpy()).astype(np.float64)
    if not profiles:  # currency one-hot (AMLWorld is multi-currency)
        for cat in tx["pay_cur"].cat.categories:
            out[f"T_cur={cat}"] = (tx["pay_cur"].to_numpy() == cat).astype(np.float64)
    for cat in tx["fmt"].cat.categories:
        out[f"T_fmt={cat}"] = (tx["fmt"].to_numpy() == cat).astype(np.float64)
    if view == "RAW":
        out["T_log_amount_recv"] = np.log1p(tx["amount_recv_raw"].to_numpy(np.float64))
        out["T_fee_ratio"] = 1.0 - tx["amount_recv_raw"].to_numpy(np.float64) / np.maximum(tx["amount_raw"].to_numpy(np.float64), AMT_EPS)
    return pd.DataFrame(out, index=tx.index)


def _start_dow(tx: pd.DataFrame) -> int:
    """Weekday (Mon=0) of the dataset start day (the day containing ``ts_min == 0``)."""
    first = tx["ts"].iloc[0]
    day0 = first.floor("D")
    return int(day0.day_of_week)


def group_P(tx: pd.DataFrame, accounts: pd.DataFrame, ref_date: pd.Timestamp) -> pd.DataFrame:
    cols = ["age", "education", "gender", "marital", "occupation", "m_type", "m_capital", "m_industry", "m_status"]
    acc = accounts[cols].copy()
    acc["age"] = acc["age"].astype("float64")
    acc["m_age_years"] = (ref_date - accounts["m_est_date"]).dt.days / 365.25
    out = {}
    for side, idx in (("src", tx["src"].to_numpy()), ("dst", tx["dst"].to_numpy())):
        for c in [*cols, "m_age_years"]:
            v = acc[c].iloc[idx].reset_index(drop=True)
            out[f"P_{side}_{c}"] = v
    df = pd.DataFrame(out)
    df.index = tx.index
    return df


def _event_table(tx: pd.DataFrame, tk: np.ndarray, hour: np.ndarray) -> dict[str, np.ndarray]:
    """Two events per transaction: sender events ``0..N-1``, receiver events ``N..2N-1``."""
    n = len(tx)
    src, dst = tx["src"].to_numpy(np.int64), tx["dst"].to_numpy(np.int64)
    amt = tx["amount"].to_numpy(np.float64)
    return {
        "acc": np.concatenate([src, dst]), "cp": np.concatenate([dst, src]),
        "role": np.concatenate([np.zeros(n, np.int64), np.ones(n, np.int64)]),
        "tk": np.concatenate([tk, tk]), "amt": np.concatenate([amt, amt]),
        "la": np.log1p(np.concatenate([amt, amt])), "hour": np.concatenate([hour, hour]),
    }


def group_B(tx: pd.DataFrame, accounts: pd.DataFrame, view: str, tk: np.ndarray, unit_s: int,
            cohorts: Cohorts | None) -> pd.DataFrame:
    n = len(tx)
    day = DAY_S // unit_s
    hour = hour_of_day(tx, view)
    ev = _event_table(tx, tk, hour)
    acc, cp, role, t, la, amt, hr = ev["acc"], ev["cp"], ev["role"], ev["tk"], ev["la"], ev["amt"], ev["hour"]
    n_acc = int(accounts["acc"].max()) + 1

    all_ix = GroupIndex(acc, t, amt=amt, sender=(role == 0).astype(np.float64))
    role_ix = GroupIndex(acc * 2 + role, t, la=la, la2=la * la)
    lo_all, hi_all = all_ix.first(acc), all_ix.before(acc, t)
    n_prior = (hi_all - lo_all).astype(np.float64)
    lo_r, hi_r = role_ix.first(acc * 2 + role), role_ix.before(acc * 2 + role, t)
    n_role = (hi_r - lo_r).astype(np.float64)

    s1, s2 = role_ix.sum("la", lo_r, hi_r), role_ix.sum("la2", lo_r, hi_r)
    mean = np.divide(s1, n_role, out=np.full(2 * n, np.nan), where=n_role > 0)
    var = np.divide(s2, n_role, out=np.full(2 * n, np.nan), where=n_role > 0) - mean * mean
    std = np.sqrt(np.maximum(var, 0))
    std[n_role < 2] = np.nan
    z = (la - mean) / np.maximum(std, STD_FLOOR)

    # time since previous event (any role), log1p seconds
    prev_t = np.where(hi_all > lo_all, (all_ix.keys[np.maximum(hi_all - 1, 0)] - acc * BIG), np.nan)
    gap = np.log1p(np.maximum(t - prev_t, 0) * unit_s)

    feats: dict[str, np.ndarray] = {
        "n_prior": n_prior, "n_prior_role": n_role,
        "amt_mean": mean, "amt_std": std, "amt_z": z, "gap_log_s": gap,
    }
    for d in (1, 7, 30):
        lo_w = all_ix.lo_window(acc, t, d * day)
        feats[f"cnt_{d}d"] = (hi_all - lo_w).astype(np.float64)
        feats[f"sum_{d}d_log"] = np.log1p(all_ix.sum("amt", lo_w, hi_all))
    n_sender = all_ix.sum("sender", lo_all, hi_all)
    feats["share_sender"] = np.divide(n_sender, n_prior, out=np.full(2 * n, np.nan), where=n_prior > 0)

    # distinct prior counterparties and new_counterparty flag (any role)
    code = acc * (n_acc + 1) + cp
    uniq, inv = np.unique(code, return_inverse=True)
    first_tk = np.full(len(uniq), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first_tk, inv, t)
    feats["new_counterparty"] = (t == first_tk[inv]).astype(np.float64)
    u_acc = uniq // (n_acc + 1)
    ord_f = np.lexsort((first_tk, u_acc))
    fk = u_acc[ord_f] * BIG + first_tk[ord_f]
    feats["n_distinct_cp"] = (np.searchsorted(fk, acc * BIG + t, side="left")
                              - np.searchsorted(fk, acc * BIG, side="left")).astype(np.float64)

    # hour-of-day deviation: 1 - share of prior events within +-1 hour of this one
    hk = np.sort((acc * 24 + hr) * BIG + t)
    near = np.zeros(2 * n)
    for dh in (-1, 0, 1):
        h2 = (hr + dh) % 24
        base = (acc * 24 + h2) * BIG
        near += np.searchsorted(hk, base + t, side="left") - np.searchsorted(hk, base, side="left")
    feats["hour_dev"] = np.where(n_prior > 0, 1.0 - near / np.maximum(n_prior, 1), np.nan)

    cols: dict[str, np.ndarray] = {}
    for name, v in feats.items():
        cols[f"B_src_{name}"] = v[:n]
        cols[f"B_dst_{name}"] = v[n:]

    if cohorts is None:  # no profiles (AMLWorld): no peer-group features
        return pd.DataFrame(cols, index=tx.index)

    # peer group (train-fitted cohorts)
    cid = pd.Categorical(cohort_ids(accounts), categories=cohorts.cohort_names).codes.astype(np.int64)
    fcode = tx["fmt"].cat.codes.to_numpy(np.int64)
    hb = hour // HOUR_BAND
    la_tx = la[:n]
    for side, role_i, a in (("src", 0, tx["src"].to_numpy(np.int64)), ("dst", 1, tx["dst"].to_numpy(np.int64))):
        c = cid[a]
        cols[f"B_peer_{side}_amt_z"] = (la_tx - cohorts.mean[c, role_i]) / np.maximum(cohorts.std[c, role_i], STD_FLOOR)
        cols[f"B_peer_{side}_fmt_share"] = cohorts.fmt_share[c, role_i, fcode]
        cols[f"B_peer_{side}_hour_share"] = cohorts.hour_share[c, role_i, hb]
    return pd.DataFrame(cols, index=tx.index)


def group_R(tx: pd.DataFrame, tk: np.ndarray, unit_s: int) -> pd.DataFrame:
    n = len(tx)
    pair = tx["pair_id"].to_numpy(np.int64)
    amt = tx["amount"].to_numpy(np.float64)
    fwd = (tx["src"].to_numpy() <= tx["dst"].to_numpy()).astype(np.float64)
    # sort by (pair, tk, amount, direction): "last" within a time key is broken by content only
    order = np.lexsort((fwd, amt, tk, pair))
    keys = pair[order] * BIG + tk[order]
    amt_s, fwd_s, tk_s = amt[order], fwd[order], tk[order]
    cum_f = np.concatenate([[0.0], np.cumsum(fwd_s)])
    lo = np.searchsorted(keys, pair * BIG, side="left")
    hi = np.searchsorted(keys, pair * BIG + tk, side="left")
    cnt = (hi - lo).astype(np.float64)
    has = hi > lo
    last_i = np.maximum(hi - 1, 0)
    nan = np.full(n, np.nan)
    gap = np.where(has, np.log1p(np.maximum(tk - tk_s[last_i], 0) * unit_s), nan)
    last_amt = amt_s[last_i]
    r_last = np.where(has, np.log((amt + AMT_EPS) / (last_amt + AMT_EPS)), nan)
    # exact median of prior pair amounts (pair histories are short: max ~126)
    med = np.full(n, np.nan)
    rows = np.flatnonzero(has)
    for s in range(0, len(rows), 200_000):
        r = rows[s:s + 200_000]
        k = int((hi[r] - lo[r]).max())
        idx = lo[r][:, None] + np.arange(k)[None, :]
        valid = np.arange(k)[None, :] < cnt[r][:, None]
        v = np.where(valid, amt_s[np.minimum(idx, len(amt_s) - 1)], np.inf)
        v.sort(axis=1)
        m = cnt[r].astype(np.int64)
        a = v[np.arange(len(r)), (m - 1) // 2]
        b = v[np.arange(len(r)), m // 2]
        med[r] = (a + b) / 2
    r_med = np.where(has, np.log((amt + AMT_EPS) / (med + AMT_EPS)), nan)
    same_dir_cnt = np.where(fwd == 1.0, cum_f[hi] - cum_f[lo], cnt - (cum_f[hi] - cum_f[lo]))
    share_same = np.where(has, same_dir_cnt / np.maximum(cnt, 1), nan)
    flip = np.where(has, (fwd_s[last_i] != fwd).astype(np.float64), nan)
    return pd.DataFrame({
        "R_n_prior_pair": cnt, "R_gap_log_s": gap, "R_ratio_last": r_last, "R_ratio_median": r_med,
        "R_share_same_dir": share_same, "R_dir_flip": flip,
    }, index=tx.index)


def group_G(tx: pd.DataFrame, tk: np.ndarray, unit_s: int, n_acc: int) -> pd.DataFrame:
    n = len(tx)
    day = DAY_S // unit_s
    src, dst = tx["src"].to_numpy(np.int64), tx["dst"].to_numpy(np.int64)
    amt = tx["amount"].to_numpy(np.float64)
    cols: dict[str, np.ndarray] = {}

    out_ix = GroupIndex(src, tk, amt=amt)  # sender-role events keyed by the sender
    in_ix = GroupIndex(dst, tk, amt=amt)   # receiver-role events keyed by the receiver
    for d in (1, 7):
        cols[f"G_src_outdeg_{d}d"] = window_distinct(src, dst, tk, src, tk, d * day)
        cols[f"G_dst_indeg_{d}d"] = window_distinct(dst, src, tk, dst, tk, d * day)
    # pass-through: sender's inflow and receiver's outflow over the previous day, relative to this amount
    in_s = in_ix.sum("amt", in_ix.lo_window(src, tk, day), in_ix.before(src, tk))
    out_r = out_ix.sum("amt", out_ix.lo_window(dst, tk, day), out_ix.before(dst, tk))
    a = np.maximum(amt, AMT_EPS)
    cols["G_src_passthru_1d_lratio"] = np.log1p(in_s / a)
    cols["G_dst_out_1d_lratio"] = np.log1p(out_r / a)

    # directed pair index: rank of src*n_acc+dst
    dcode = src * n_acc + dst
    uniq = np.unique(dcode)
    rank = np.searchsorted(uniq, dcode)
    d_ix = GroupIndex(rank, tk)

    def lookup(code: np.ndarray) -> np.ndarray:
        r = np.searchsorted(uniq, code)
        r = np.minimum(r, len(uniq) - 1)
        return np.where(uniq[r] == code, r, -1)

    rev = lookup(dst * n_acc + src)
    has_rev = np.zeros(n, dtype=bool)
    m = rev >= 0
    has_rev[m] = d_ix.before(rev[m], tk[m]) > d_ix.first(rev[m])
    cols["G_reciprocal"] = has_rev.astype(np.float64)

    # 2-hop return: prior dst -> x at t1 and x -> src at t2 with t - 7d <= t1 < t2 < t
    w = 7 * day
    lo = out_ix.lo_window(dst, tk, w)
    hi = out_ix.before(dst, tk)
    cnt = hi - lo
    found = np.zeros(n, dtype=bool)
    ord_x = out_ix.order  # sorted position -> original row (sender events are row-aligned)
    cum = np.cumsum(cnt)
    start = 0
    while start < n:
        end = int(np.searchsorted(cum, cum[start - 1] + 20_000_000 if start else 20_000_000, side="right"))
        end = max(end, start + 1)
        c = cnt[start:end]
        tot = int(c.sum())
        if tot:
            row = np.repeat(np.arange(start, end), c)
            offs = np.arange(tot) - np.repeat(np.cumsum(c) - c, c)
            pos = lo[row] + offs
            ev_row = ord_x[pos]          # transaction of the dst -> x event
            x, t1 = dst[ev_row], tk[ev_row]
            r2 = lookup(x * n_acc + src[row])  # directed pair x -> src
            ok = r2 >= 0
            hit = np.zeros(tot, dtype=bool)
            if ok.any():
                a_pos = np.searchsorted(d_ix.keys, r2[ok] * BIG + t1[ok], side="right")
                b_pos = d_ix.before(r2[ok], tk[row[ok]])
                hit[ok] = b_pos > a_pos
            found[start:end] = np.bincount(row - start, weights=hit, minlength=end - start) > 0
        start = end
    cols["G_twohop_return_7d"] = found.astype(np.float64)
    return pd.DataFrame(cols, index=tx.index)


def group_X(tx: pd.DataFrame, tk: np.ndarray) -> pd.DataFrame:
    """Burst group: number of *other* transactions with the same time key (off by default)."""
    df = pd.DataFrame({"tk": tk, "p": tx["pair_id"].to_numpy(), "s": tx["src"].to_numpy(), "d": tx["dst"].to_numpy()})
    out = {}
    for name, key in (("pair", "p"), ("src", "s"), ("dst", "d")):
        out[f"X_burst_{name}"] = (df.groupby(["tk", key]).tk.transform("size") - 1).to_numpy(np.float64)
    return pd.DataFrame(out, index=tx.index)


# --------------------------------------------------------------------------- build


def compute(tx: pd.DataFrame, accounts: pd.DataFrame, view: str = "SANITISED",
            groups: tuple[str, ...] = DEFAULT_GROUPS, cohorts: Cohorts | None = None,
            ref_date: pd.Timestamp | None = None, cur_stats: tuple[np.ndarray, np.ndarray] | None = None) -> pd.DataFrame:
    """Compute feature groups for every row of ``tx`` (must be sorted by time, ``row_id`` = position)."""
    bad = set(groups) - set(ALL_GROUPS)
    if bad:
        raise ValueError(f"unknown groups {sorted(bad)}")
    tk, unit_s = time_key(tx, view)
    if np.any(np.diff(tk) < 0):
        raise ValueError("tx must be sorted by time")
    n_acc = int(accounts["acc"].max()) + 1
    profiles = has_profile_columns(accounts)
    if "P" in groups and not profiles:
        raise ValueError("group P needs account profiles (not available for this dataset)")
    if "B" in groups and cohorts is None and profiles:
        cohorts = fit_cohorts(tx, accounts, view)
    if "P" in groups and ref_date is None:
        ref_date = pd.Timestamp(json.loads((artifacts_dir("transxion") / "profile_meta.json").read_text())["ref_date"])
    parts = []
    if "T" in groups:
        parts.append(group_T(tx, accounts, view, cur_stats))
    if "P" in groups:
        parts.append(group_P(tx, accounts, ref_date))
    if "B" in groups:
        parts.append(group_B(tx, accounts, view, tk, unit_s, cohorts))
    if "R" in groups:
        parts.append(group_R(tx, tk, unit_s))
    if "G" in groups:
        parts.append(group_G(tx, tk, unit_s, n_acc))
    if "X" in groups:
        parts.append(group_X(tx, tk))
    out = pd.concat(parts, axis=1)
    out = out.astype({c: np.float32 for c in out.columns if out[c].dtype == np.float64})
    if view == "SANITISED":
        sanitize.assert_clean(list(out.columns))
    out.insert(0, "row_id", tx["row_id"].to_numpy(np.int32))
    return out.reset_index(drop=True)


def build(dataset: str = "transxion", view: str = "SANITISED", groups: tuple[str, ...] = DEFAULT_GROUPS,
          tag: str | None = None) -> Path:
    """Build ``artifacts/<dataset>/feat_<view>[_tag].parquet`` keyed by ``row_id``."""
    tx = load_tx(dataset)
    accounts = load_accounts(dataset)
    feats = compute(tx, accounts, view, groups)
    path = artifacts_dir(dataset) / f"feat_{view}{'_' + tag if tag else ''}.parquet"
    feats.to_parquet(path, index=False)
    meta = {"view": view, "groups": list(groups), "columns": [c for c in feats.columns if c != "row_id"],
            "cohorts": fit_cohorts(tx, accounts, view).to_json() if "B" in groups and has_profile_columns(accounts) else None}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="transxion")
    ap.add_argument("--view", default="SANITISED", choices=["SANITISED", "RAW"])
    ap.add_argument("--groups", default="".join(DEFAULT_GROUPS), help="letters, e.g. TPBRG or TPBRGX")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args(argv)
    print(build(a.dataset, a.view, tuple(a.groups), a.tag))


if __name__ == "__main__":
    main()
