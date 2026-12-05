"""Evasion edit operators for the stress test.

Re-implemented from the TransXion paper's description; no third-party code is imported.
Each operator acts on a transaction table and returns a new table plus edit-log
entries. Operators touch **test-split laundering edges of one component** only.

Conventions:

- Rows are identified across edits by ``raw_row`` (``row_id`` changes on re-sort).
  New rows get fresh ``raw_row`` values above the current maximum.
- Operators leave the table unsorted. :func:`finalize` re-sorts by ``(ts, raw_row)``,
  reassigns ``row_id``, recomputes ``ts_min`` and ``pair_id``.
- An operator returns ``None`` (and draws nothing from the RNG) when it is not
  applicable; :func:`apply_edits` draws operators uniformly among the applicable ones.
- Edited rows keep ``y``, get ``injected = True`` and, where the amount is set by the
  operator, ``amount_raw = amount_recv_raw = amount`` (at most 2 decimals, no fee gap).
- Replacement accounts are always **person** accounts active in the original test
  split and outside the component (a merchant would add a merchant-sent edge).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from amlgnn import data

OPERATOR_NAMES = ("inject_intermediary", "split_account", "merge_accounts", "adjust")
DELTA_MIN_S, DELTA_MAX_S = 10 * 60, 6 * 3600  # inject_intermediary delay
MAX_FEE_FRAC = 0.02  # inject_intermediary second-leg shrink
ADJUST_AMOUNT = (0.8, 1.2)
ADJUST_SHIFT_S = 6 * 3600
LOG_COLUMNS = ["edit_idx", "op", "comp_id", "raw_rows_changed", "raw_rows_added", "raw_rows_dropped", "details"]


@dataclass
class EditContext:
    """Facts about the original table that every edit needs, plus the running counter for new raw_row ids."""

    is_merchant: np.ndarray  # bool per account index
    bank: np.ndarray  # bank index per account index
    pool: np.ndarray  # person accounts active in the original test split
    t_lo: pd.Timestamp  # first / last timestamp of the original test split
    t_hi: pd.Timestamp
    raw_row_max: int = -1  # largest raw_row ever used (original table or an earlier edit); new rows are numbered above it


Entry = dict
OpResult = tuple[pd.DataFrame, Entry] | None
Operator = Callable[[pd.DataFrame, int, EditContext, np.random.Generator], OpResult]


def make_context(tx: pd.DataFrame, accounts: pd.DataFrame) -> EditContext:
    n = int(accounts["acc"].max()) + 1
    is_m = np.zeros(n, dtype=bool)
    bank = np.zeros(n, dtype=np.int16)
    is_m[accounts["acc"].to_numpy()] = accounts["is_merchant"].to_numpy(bool)
    bank[accounts["acc"].to_numpy()] = accounts["bank"].to_numpy()
    test = (tx["split"] == "test").to_numpy()
    active = np.unique(np.concatenate([tx["src"].to_numpy()[test], tx["dst"].to_numpy()[test]]))
    pool = active[~is_m[active]]
    ts = tx["ts"][test]
    return EditContext(is_m, bank, pool.astype(np.int32), pd.Timestamp(ts.min()), pd.Timestamp(ts.max()),
                       int(tx["raw_row"].max()))


# --------------------------------------------------------------------------- helpers


def _editable(tx: pd.DataFrame, comp: int) -> np.ndarray:
    """Positions of test-split laundering rows of component ``comp``."""
    m = (tx["comp_id"].to_numpy() == comp) & (tx["y"].to_numpy() == 1) & (tx["split"] == "test").to_numpy()
    return np.flatnonzero(m)


def _component_accounts(tx: pd.DataFrame, comp: int) -> np.ndarray:
    m = tx["comp_id"].to_numpy() == comp
    return np.unique(np.concatenate([tx["src"].to_numpy()[m], tx["dst"].to_numpy()[m]]))


def _candidates(tx: pd.DataFrame, comp: int, ctx: EditContext) -> np.ndarray:
    return np.setdiff1d(ctx.pool, _component_accounts(tx, comp))


def _set_amount(tx: pd.DataFrame, pos: int, amount: float) -> None:
    tx.iloc[pos, tx.columns.get_loc("amount")] = amount
    tx.iloc[pos, tx.columns.get_loc("amount_raw")] = amount
    tx.iloc[pos, tx.columns.get_loc("amount_recv_raw")] = amount
    tx.iloc[pos, tx.columns.get_loc("zero_fee")] = True


def _mark(tx: pd.DataFrame, pos: int) -> None:
    tx.iloc[pos, tx.columns.get_loc("injected")] = True


def _set_acc(tx: pd.DataFrame, pos: int, role: str, acc: int, ctx: EditContext) -> None:
    tx.iloc[pos, tx.columns.get_loc(role)] = acc
    tx.iloc[pos, tx.columns.get_loc(f"{role}_bank")] = ctx.bank[acc]


def _entry(op: str, comp: int, changed=(), added=(), dropped=(), **details) -> Entry:
    return {"op": op, "comp_id": comp, "raw_rows_changed": [int(r) for r in changed],
            "raw_rows_added": [int(r) for r in added], "raw_rows_dropped": [int(r) for r in dropped],
            "details": details}


# --------------------------------------------------------------------------- operators


def inject_intermediary(tx: pd.DataFrame, comp: int, ctx: EditContext, rng: np.random.Generator) -> OpResult:
    """Replace u -> v (a, t) by u -> w (a, t) and w -> v (a', t + delta)."""
    rows = _editable(tx, comp)
    ts = tx["ts"].to_numpy()[rows]
    ok = rows[ts + np.timedelta64(DELTA_MIN_S, "s") <= np.datetime64(ctx.t_hi)]
    cands = _candidates(tx, comp, ctx)
    if len(ok) == 0 or len(cands) == 0:
        return None
    pos = int(rng.choice(ok))
    w = int(rng.choice(cands))
    t = pd.Timestamp(tx["ts"].iloc[pos])
    delta = int(rng.integers(DELTA_MIN_S, DELTA_MAX_S + 1))
    delta = min(delta, int((ctx.t_hi - t).total_seconds()))  # stay inside the test split
    a = float(tx["amount"].iloc[pos])
    a2 = max(round(a * (1.0 - rng.uniform(0.0, MAX_FEE_FRAC)), 2), 0.01)
    u, v = int(tx["src"].iloc[pos]), int(tx["dst"].iloc[pos])

    second = tx.iloc[[pos]].copy()
    second.index = [len(tx)]
    tx = pd.concat([tx, second])  # row `len(tx)-1` is the new leg
    new = len(tx) - 1
    # never reuse an id, not even one of a new row that a later merge dropped again
    ctx.raw_row_max = max(int(tx["raw_row"].iloc[:-1].max()), ctx.raw_row_max) + 1
    tx.iloc[new, tx.columns.get_loc("raw_row")] = ctx.raw_row_max
    _set_acc(tx, pos, "dst", w, ctx)
    _set_amount(tx, pos, a)
    _mark(tx, pos)
    _set_acc(tx, new, "src", w, ctx)
    _set_acc(tx, new, "dst", v, ctx)
    tx.iloc[new, tx.columns.get_loc("ts")] = t + pd.Timedelta(seconds=delta)
    _set_amount(tx, new, a2)
    _mark(tx, new)
    return tx.reset_index(drop=True), _entry(
        "inject_intermediary", comp, changed=[tx["raw_row"].iloc[pos]], added=[tx["raw_row"].iloc[new]],
        u=u, v=v, w=w, amount=a, amount_second=a2, delta_s=delta)


def split_account(tx: pd.DataFrame, comp: int, ctx: EditContext, rng: np.random.Generator) -> OpResult:
    """Move a random half of an account's laundering edges to a mule account."""
    rows = _editable(tx, comp)
    src, dst = tx["src"].to_numpy(), tx["dst"].to_numpy()
    rows = rows[src[rows] != dst[rows]]
    inc: dict[int, list[int]] = {}
    for p in rows:
        inc.setdefault(int(src[p]), []).append(int(p))
        inc.setdefault(int(dst[p]), []).append(int(p))
    eligible = sorted(a for a, ps in inc.items() if len(ps) >= 2)
    cands = _candidates(tx, comp, ctx)
    if not eligible or len(cands) == 0:
        return None
    u = int(rng.choice(eligible))
    mule = int(rng.choice(cands))
    ps = inc[u]
    moved = sorted(int(p) for p in rng.choice(ps, size=len(ps) // 2, replace=False))
    tx = tx.copy()
    for p in moved:
        _set_acc(tx, p, "src" if src[p] == u else "dst", mule, ctx)
        _mark(tx, p)
    return tx, _entry("split_account", comp, changed=tx["raw_row"].iloc[moved], u=u, mule=mule,
                      n_edges=len(ps), n_moved=len(moved))


def merge_accounts(tx: pd.DataFrame, comp: int, ctx: EditContext, rng: np.random.Generator) -> OpResult:
    """Relabel account x as z inside the component's test edges; edges that become self-loops are dropped.

    ``x`` and ``z`` share the same merchant flag, so no merchant-sent edge appears.
    """
    rows = _editable(tx, comp)
    src, dst = tx["src"].to_numpy(), tx["dst"].to_numpy()
    accs = np.unique(np.concatenate([src[rows], dst[rows]]))
    if len(accs) < 3:
        return None
    groups = [g for g in (accs[ctx.is_merchant[accs]], accs[~ctx.is_merchant[accs]]) if len(g) >= 2]
    if not groups:
        return None
    pool = np.concatenate(groups)
    x = int(rng.choice(pool))
    same = accs[ctx.is_merchant[accs] == ctx.is_merchant[x]]
    z = int(rng.choice(same[same != x]))
    tx = tx.copy()
    changed, dropped = [], []
    for p in rows:
        hit = False
        for role in ("src", "dst"):
            if tx[role].iloc[p] == x:
                _set_acc(tx, int(p), role, z, ctx)
                hit = True
        if not hit:
            continue
        if tx["src"].iloc[p] == tx["dst"].iloc[p]:
            dropped.append(int(p))
        else:
            _mark(tx, int(p))
            changed.append(int(p))
    raw = tx["raw_row"].to_numpy()
    entry = _entry("merge_accounts", comp, changed=raw[changed], dropped=raw[dropped], x=x, z=z)
    keep = np.ones(len(tx), dtype=bool)
    keep[dropped] = False
    return tx[keep].reset_index(drop=True), entry


def adjust(tx: pd.DataFrame, comp: int, ctx: EditContext, rng: np.random.Generator) -> OpResult:
    """Scale one laundering edge's amount by U(0.8, 1.2) and shift its time by U(-6h, +6h)."""
    rows = _editable(tx, comp)
    if len(rows) == 0:
        return None
    pos = int(rng.choice(rows))
    a = float(tx["amount"].iloc[pos])
    a2 = max(round(a * rng.uniform(*ADJUST_AMOUNT), 2), 0.01)
    shift = int(rng.integers(-ADJUST_SHIFT_S, ADJUST_SHIFT_S + 1))
    t = pd.Timestamp(tx["ts"].iloc[pos])
    t2 = min(max(t + pd.Timedelta(seconds=shift), ctx.t_lo), ctx.t_hi)
    tx = tx.copy()
    tx.iloc[pos, tx.columns.get_loc("ts")] = t2
    _set_amount(tx, pos, a2)
    _mark(tx, pos)
    return tx, _entry("adjust", comp, changed=[tx["raw_row"].iloc[pos]], amount=a, amount_new=a2,
                      shift_s=int((t2 - t).total_seconds()))


OPERATORS: dict[str, Operator] = {
    "inject_intermediary": inject_intermediary,
    "split_account": split_account,
    "merge_accounts": merge_accounts,
    "adjust": adjust,
}


# --------------------------------------------------------------------------- driver


def finalize(tx: pd.DataFrame, original: pd.DataFrame) -> pd.DataFrame:
    """Re-sort by ``(ts, raw_row)``, reassign ``row_id``, recompute ``ts_min`` and ``pair_id``."""
    out = tx.sort_values(["ts", "raw_row"], kind="stable").reset_index(drop=True)
    t0 = pd.Timestamp(original["ts"].iloc[0]).floor("min") - pd.Timedelta(minutes=int(original["ts_min"].iloc[0]))
    out["ts_min"] = ((out["ts"] - t0).dt.total_seconds() // 60).astype(original["ts_min"].dtype)
    out["row_id"] = np.arange(len(out), dtype=original["row_id"].dtype)
    out["pair_id"] = data.pair_ids(out["src"].to_numpy(), out["dst"].to_numpy())
    for c in original.columns:
        if out[c].dtype != original[c].dtype:
            out[c] = out[c].astype(original[c].dtype)
    return out[list(original.columns)]


def apply_edits(
    tx: pd.DataFrame,
    accounts: pd.DataFrame,
    budget: int,
    seed: int,
    ops: tuple[str, ...] = OPERATOR_NAMES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply ``budget`` edits to every laundering component that has test rows.

    Operators are drawn uniformly among those applicable to the component's current
    state (a random permutation, first applicable wins). Budget 0 returns an exact
    copy of ``tx``. Returns ``(edited_table, edit_log)``.
    """
    unknown = set(ops) - set(OPERATORS)
    if unknown:
        raise ValueError(f"unknown operators {sorted(unknown)}")
    if budget == 0:
        return tx.copy(), pd.DataFrame(columns=LOG_COLUMNS)
    ctx = make_context(tx, accounts)
    rng = np.random.default_rng(seed)
    # Operators only read laundering-component rows (comp_id >= 0 iff y == 1), so they work on that slice
    # (a few thousand rows) instead of copying the whole table at every edit.
    in_comp = (tx["comp_id"] >= 0).to_numpy()
    rest = tx[~in_comp]
    work = tx[in_comp].reset_index(drop=True)
    test_laundering = (work["y"] == 1) & (work["split"] == "test")
    comps = np.unique(work.loc[test_laundering, "comp_id"].to_numpy())
    log: list[Entry] = []
    for comp in comps:
        for _ in range(budget):
            for name in rng.permutation(list(ops)):
                res = OPERATORS[str(name)](work, int(comp), ctx, rng)
                if res is not None:
                    work, entry = res
                    log.append(entry)
                    break
            else:
                log.append(_entry("none", int(comp)))
    out = finalize(pd.concat([rest, work], ignore_index=True), tx)
    df = pd.DataFrame(log, columns=[c for c in LOG_COLUMNS if c != "edit_idx"])
    df.insert(0, "edit_idx", np.arange(len(df)))
    return out, df
