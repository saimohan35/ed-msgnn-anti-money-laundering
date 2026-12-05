import itertools
import random

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from amlgnn import data
from amlgnn.data import (
    REFERENCE_TRANSXION,
    classify_typology,
    decimal_places,
    has_long_cycle,
    laundering_components,
    pair_ids,
    split_labels,
)

ARTIFACTS = data.artifacts_dir("transxion")
HAVE_ARTIFACTS = (ARTIFACTS / "tx.parquet").exists()
needs_artifacts = pytest.mark.skipif(not HAVE_ARTIFACTS, reason="run `python -m amlgnn.data` first")


# --------------------------------------------------------------------------- unit


def test_decimal_places_from_strings():
    s = pd.Series(["8.06", "9.059717", "10", "1.5", "0.100", " 3.14 "])
    assert decimal_places(s).tolist() == [2, 6, 0, 1, 3, 2]


def test_split_labels_positions():
    lab = split_labels(10)
    assert lab.tolist() == ["train"] * 6 + ["val"] * 2 + ["test"] * 2


def test_pair_ids_unordered():
    src = np.array([0, 1, 0, 2, 2])
    dst = np.array([1, 0, 2, 0, 2])
    p = pair_ids(src, dst)
    assert p[0] == p[1] and p[2] == p[3] and len({p[0], p[2], p[4]}) == 3


def _g(edges, nodes=()):
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from(edges)
    return g


@pytest.mark.parametrize("edges,expected", [
    ([(0, 0)], "self"),
    ([(0, 1)], "pair"),
    ([(0, 1), (1, 0)], "pair"),
    ([(0, 1), (1, 2), (2, 0)], "cycle"),
    ([(0, 1), (0, 2), (0, 3)], "fan_out"),
    ([(1, 0), (2, 0), (3, 0)], "fan_in"),
    ([(0, 1), (1, 2), (2, 3)], "chain"),
    ([(0, 1), (1, 0), (1, 2), (2, 1)], "mixed"),  # bidirected path: no cycle of length >= 3
    ([(0, 1), (0, 2), (1, 3)], "mixed"),
    ([(0, 1), (0, 2), (0, 0)], "fan_out"),  # self-loop ignored for degrees
])
def test_classify_typology(edges, expected):
    assert classify_typology(_g(edges)) == expected


def _brute_long_cycle(g: nx.DiGraph) -> bool:
    return any(len(c) >= 3 for c in nx.simple_cycles(g))


def test_has_long_cycle_matches_brute_force():
    rng = random.Random(0)
    for _ in range(400):
        n = rng.randint(2, 6)
        edges = [(u, v) for u, v in itertools.permutations(range(n), 2) if rng.random() < 0.3]
        g = _g(edges, range(n))
        assert has_long_cycle(g) == _brute_long_cycle(g), edges


def test_laundering_components_numbering():
    src = np.array([5, 0, 1, 7, 2])
    dst = np.array([6, 1, 2, 8, 3])
    y = np.array([0, 1, 1, 0, 1], dtype=np.int8)
    comp, typ = laundering_components(src, dst, y)
    assert comp.tolist() == [-1, 0, 0, -1, 0]
    assert typ == ["chain"]


def _toy_csv(path, header_account="Account"):
    rows = [
        "2025-01-01 00:00:29,10,A1,20,A2,5.00,CNY,5.00,CNY,Cash,0",
        "2025-01-01 00:00:10,10,A1,20,A2,4.99,CNY,5.00,CNY,Card,0",
        "2025-01-01 00:01:00,20,A2,10,A1,9.059717,CNY,9.059717,CNY,Mobile,1",
        "2025-01-01 00:02:00,20,A2,30,M1,3.10,CNY,3.123,CNY,Mobile,0",
        "2025-01-02 00:00:00,30,M1,10,A1,1.00,USD,7.10,CNY,Transfer,0",
    ]
    hdr = f"Timestamp,From Bank,{header_account},To Bank,{header_account},Amount Received,Receiving Currency," \
          "Amount Paid,Payment Currency,Payment Format,Is Laundering"
    path.write_text("\n".join([hdr, *rows]) + "\n")


@pytest.mark.parametrize("header_account", ["Account", "From Account"])
def test_build_tx_frame_toy(tmp_path, header_account):
    p = tmp_path / "tx.csv"
    _toy_csv(p, header_account)
    raw = data.read_tx_csv(p)
    tx = data.build_tx_frame(raw, {"A1": 0, "A2": 1, "M1": 2}, {"10": 0, "20": 1, "30": 2})
    assert tx["raw_row"].tolist() == [1, 0, 2, 3, 4]  # sorted by (ts, raw_row)
    assert tx["row_id"].tolist() == list(range(5))
    assert tx["ts_min"].tolist() == [0, 0, 1, 2, 1440]
    assert tx["injected"].tolist() == [False, False, True, True, False]
    assert tx["zero_fee"].tolist() == [False, True, True, False, False]
    assert tx["amount"].tolist() == [5.0, 5.0, 9.06, 3.12, 7.10]
    assert tx["comp_id"].tolist() == [-1, -1, 0, -1, -1]
    assert tx["typology"].astype(str).tolist() == ["", "", "pair", "", ""]
    assert tx["split"].astype(str).tolist() == ["train"] * 3 + ["val", "test"]
    assert tx["pair_id"].iloc[0] == tx["pair_id"].iloc[2]
    assert str(tx["ts"].dtype) == "datetime64[s]"
    assert tx["src"].dtype == np.int32 and tx["src_bank"].dtype == np.int16


# --------------------------------------------------------------------------- real data


@needs_artifacts
def test_reference_counts():
    tx = data.load_tx(columns=["y", "injected", "split", "comp_id"])
    acc = data.load_accounts()
    got = data.reference_counts(tx, acc)
    for k, v in REFERENCE_TRANSXION.items():
        assert got[k] == v, k
    assert got["positives_not_injected"] == 0


@needs_artifacts
def test_tx_table_contract():
    tx = data.load_tx()
    expected = ["row_id", "raw_row", "ts", "ts_min", "src", "dst", "src_bank", "dst_bank", "amount_raw",
                "amount_recv_raw", "amount", "pay_cur", "recv_cur", "fmt", "y", "injected", "zero_fee",
                "split", "pair_id", "comp_id", "typology"]
    assert list(tx.columns) == expected
    assert (tx["row_id"].to_numpy() == np.arange(len(tx))).all()
    assert tx["ts"].is_monotonic_increasing and tx["ts_min"].is_monotonic_increasing
    assert ((tx["comp_id"] >= 0) == (tx["y"] == 1)).all()
    assert ((tx["typology"].astype(str) != "") == (tx["y"] == 1)).all()


@needs_artifacts
def test_decimals_rule_on_test_split():
    tx = data.load_tx(columns=["y", "injected", "split"])
    t = tx[tx["split"] == "test"]
    tp = (t["injected"] & (t["y"] == 1)).sum()
    assert round(tp / t["injected"].sum(), 3) == 0.333
    assert tp / (t["y"] == 1).sum() == 1.0


@needs_artifacts
def test_profile_meta():
    import json

    meta = json.loads((ARTIFACTS / "profile_meta.json").read_text())
    prof = np.load(ARTIFACTS / "profile.npy")
    assert prof.shape == (REFERENCE_TRANSXION["accounts"], meta["dim"])
    assert np.isfinite(prof).all()
