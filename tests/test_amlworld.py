"""AMLWorld loading rules, tail definition and rule baselines (synthetic data)."""

import numpy as np
import pandas as pd

from amlgnn import audit_amlworld as aw
from amlgnn.data import build_tx_frame

RAW_COLS = ["Timestamp", "From Bank", "From Account", "To Bank", "To Account", "Amount Received",
            "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]


def _raw() -> pd.DataFrame:
    rows = [
        ["2022/09/01 00:20", "010", "A", "010", "A", "5.00", "US Dollar", "5.00", "US Dollar", "ACH", "0"],
        ["2022/09/01 00:05", "01", "B", "02", "C", "1.2345", "Euro", "1.2345", "Euro", "Cheque", "1"],
        ["2022/09/01 00:05", "01", "B", "02", "C", "2.00", "Euro", "2.00", "Euro", "ACH", "0"],
    ]
    df = pd.DataFrame(rows, columns=RAW_COLS)
    df["from_key"] = df["From Bank"] + "_" + df["From Account"]
    df["to_key"] = df["To Bank"] + "_" + df["To Account"]
    df["raw_row"] = np.arange(len(df), dtype=np.int32)
    return df


def test_build_tx_frame_amlworld_conventions():
    keys = sorted(set(_raw()["from_key"]) | set(_raw()["to_key"]))
    tx = build_tx_frame(_raw(), {k: i for i, k in enumerate(keys)}, {"01": 0, "010": 1, "02": 2},
                        ts_format="%Y/%m/%d %H:%M", injected_defined=False, from_key="from_key", to_key="to_key")
    assert list(tx["raw_row"]) == [1, 2, 0]  # sorted by (ts, raw_row)
    assert not tx["injected"].any()  # undefined for AMLWorld, even with 4 decimals
    assert list(tx["ts_min"]) == [5, 5, 20]


def _tx(day_counts: dict[str, int]) -> pd.DataFrame:
    ts = np.concatenate([np.full(n, np.datetime64(d + "T12:00:00", "s")) for d, n in day_counts.items()])
    return pd.DataFrame({"ts": pd.Series(ts).astype("datetime64[s]")})


def test_tail_starts_after_last_day_with_enough_rows():
    tx = _tx({"2022-09-01": 10_000, "2022-09-02": 12_000, "2022-09-03": 9_999, "2022-09-04": 20})
    assert aw.tail_start(tx["ts"]) == pd.Timestamp("2022-09-03")
    assert aw.tail_mask(tx, pd.Timestamp("2022-09-03")).sum() == 9_999 + 20


def test_rule_scores():
    tx = pd.DataFrame({
        "ts": pd.to_datetime(["2022-09-01", "2022-09-11", "2022-09-12"]).astype("datetime64[s]"),
        "fmt": pd.Categorical(["ACH", "Wire", "ACH"]),
    })
    r = aw.rule_scores(tx, pd.Timestamp("2022-09-11"))
    assert list(r["rule_ach"]) == [True, False, True]
    assert list(r["rule_tail"]) == [False, True, True]
