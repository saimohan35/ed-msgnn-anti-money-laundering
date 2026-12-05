"""SANITISED view: a column whitelist over ``tx.parquet``.

Models in the SANITISED view may use ``amount`` (Amount Paid rounded to 2
decimals), ``ts_min`` and fields derived from them. The raw amounts, the
received amount, the zero-fee flag, second-level time and ordering, and the
evaluation-only columns are forbidden.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

# Keys and context columns carried by the view. ``row_id`` and ``raw_row`` encode
# second-level order, so they are keys only, never features.
KEY_COLUMNS = ("row_id", "split")
SANITISED_COLUMNS = (
    "row_id", "ts_min", "src", "dst", "src_bank", "dst_bank", "amount",
    "pay_cur", "recv_cur", "fmt", "split", "pair_id",
)
# ``recv_cur`` stays: pay != recv currency is context, not fee information.

# Exact column names never allowed as SANITISED model inputs.
FORBIDDEN_EXACT = frozenset({
    "raw_row", "ts", "amount_raw", "amount_recv_raw", "zero_fee",
    "y", "injected", "comp_id", "typology",
})
# Substrings that mark a derived feature as forbidden (e.g. ``T_fee_ratio``).
FORBIDDEN_SUBSTRINGS = (
    "amount_raw", "amount_recv", "recv_raw", "zero_fee", "fee_ratio", "fee",
    "decimal", "injected", "raw_row", "ts_sec", "second",
)


def forbidden_names(names: Iterable[str]) -> list[str]:
    """Return the names that are not allowed in the SANITISED view."""
    bad = []
    for name in names:
        n = str(name)
        low = n.lower()
        if n in KEY_COLUMNS:
            continue
        if n in FORBIDDEN_EXACT or any(s in low for s in FORBIDDEN_SUBSTRINGS):
            bad.append(n)
    return bad


def assert_clean(df_or_feature_names: pd.DataFrame | Iterable[str]) -> None:
    """Raise ``ValueError`` if any column / feature name is forbidden in SANITISED."""
    names = df_or_feature_names.columns if isinstance(df_or_feature_names, pd.DataFrame) else df_or_feature_names
    bad = forbidden_names(names)
    if bad:
        raise ValueError(f"forbidden in SANITISED view: {bad}")


def sanitised_view(tx: pd.DataFrame) -> pd.DataFrame:
    """Return the SANITISED columns of ``tx`` (a copy)."""
    out = tx.loc[:, list(SANITISED_COLUMNS)].copy()
    assert_clean(out)
    return out
