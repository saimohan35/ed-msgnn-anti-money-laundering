"""Load raw TransXion CSVs into the canonical transaction and account tables.

Outputs, under ``artifacts/<dataset>/``:

- ``tx.parquet``: one row per transaction, sorted by ``(ts, raw_row)``.
- ``accounts.parquet``: one row per account that appears in ``tx.csv``.
- ``profile.npy`` + ``profile_meta.json``: the static profile vector ``P(acc)``.

Run: ``uv run python -m amlgnn.data --dataset transxion``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from amlgnn.config import REPO_ROOT

TX_COLUMNS = [
    "Timestamp", "From Bank", "From Account", "To Bank", "To Account",
    "Amount Received", "Receiving Currency", "Amount Paid",
    "Payment Currency", "Payment Format", "Is Laundering",
]

SPLIT_FRACTIONS = (0.6, 0.2, 0.2)
SPLITS = ("train", "val", "test")
TYPOLOGIES = ("self", "pair", "cycle", "fan_out", "fan_in", "chain", "mixed")


@dataclass(frozen=True)
class DatasetPaths:
    tx_csv: Path
    person_csv: Path | None
    merchant_csv: Path | None
    ts_format: str = "%Y-%m-%d %H:%M:%S"
    has_profiles: bool = True


DATASETS: dict[str, DatasetPaths] = {
    "transxion": DatasetPaths(
        tx_csv=REPO_ROOT / "data" / "TransXion" / "data" / "tx.csv",
        person_csv=REPO_ROOT / "data" / "TransXion" / "data" / "person.csv",
        merchant_csv=REPO_ROOT / "data" / "TransXion" / "data" / "merchant.csv",
    ),
    # IBM AMLWorld HI-Small: no profiles, minute-resolution timestamps.
    "amlworld": DatasetPaths(
        tx_csv=REPO_ROOT / "data" / "amlworld" / "HI-Small_Trans.csv",
        person_csv=None,
        merchant_csv=None,
        ts_format="%Y/%m/%d %H:%M",
        has_profiles=False,
    ),
}

# Reference values for TransXion.
REFERENCE_TRANSXION = {
    "rows": 3_029_170,
    "positives": 4_641,
    "injected": 13_921,
    "positives_per_split": {"train": 2_960, "val": 779, "test": 902},
    "injected_per_split": {"train": 8_883, "val": 2_332, "test": 2_706},
    "accounts": 47_526,
    "persons": 46_197,
    "merchants": 1_329,
    "components": 1_804,
}


def artifacts_dir(dataset: str, root: Path = REPO_ROOT) -> Path:
    return root / "artifacts" / dataset


# --------------------------------------------------------------------------- raw reading


def decimal_places(s: pd.Series) -> np.ndarray:
    """Number of characters after the decimal point of each string (0 if no point)."""
    s = s.astype(str).str.strip()
    pos = s.str.find(".").to_numpy()
    length = s.str.len().to_numpy()
    return np.where(pos >= 0, length - pos - 1, 0).astype(np.int16)


def read_tx_csv(path: Path) -> pd.DataFrame:
    """Read ``tx.csv`` positionally (the header may repeat ``Account``).

    Amount Paid is kept as a string column ``amount_paid_str`` so decimal places
    can be counted before parsing.
    """
    with path.open(encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    if len(header) != len(TX_COLUMNS):
        raise ValueError(f"{path}: expected {len(TX_COLUMNS)} columns, got {header}")
    dtype = {c: str for c in TX_COLUMNS}
    df = pd.read_csv(path, skiprows=1, header=None, names=TX_COLUMNS, dtype=dtype,
                     keep_default_na=False, engine="c")
    df["raw_row"] = np.arange(len(df), dtype=np.int32)
    return df


# --------------------------------------------------------------------------- graph helpers


def _laundering_digraph(src: np.ndarray, dst: np.ndarray) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_edges_from(zip(src.tolist(), dst.tolist()))
    return g


def has_long_cycle(g: nx.DiGraph) -> bool:
    """True if ``g`` has a simple directed cycle of length >= 3.

    A strongly connected component with >= 3 nodes has no such cycle exactly
    when every arc is reciprocated and the underlying undirected graph is a tree.
    """
    h = g.copy()
    h.remove_edges_from(nx.selfloop_edges(h))
    for scc in nx.strongly_connected_components(h):
        if len(scc) < 3:
            continue
        sub = h.subgraph(scc)
        if any(not sub.has_edge(v, u) for u, v in sub.edges()):
            return True
        if not nx.is_tree(sub.to_undirected(as_view=False)):
            return True
    return False


def classify_typology(g: nx.DiGraph) -> str:
    """Typology of one laundering component. ``g`` has parallel edges collapsed."""
    n = g.number_of_nodes()
    if n == 1:
        return "self"
    if n == 2:
        return "pair"
    if has_long_cycle(g):
        return "cycle"
    h = g.copy()
    h.remove_edges_from(nx.selfloop_edges(h))
    outd, ind = dict(h.out_degree()), dict(h.in_degree())

    def star(out_deg: dict, in_deg: dict) -> bool:
        hubs = [v for v in h if out_deg[v] >= 2]
        if len(hubs) != 1:
            return False
        hub = hubs[0]
        return all(in_deg[v] == 1 and out_deg[v] == 0 for v in h if v != hub) and in_deg[hub] == 0

    if star(outd, ind):
        return "fan_out"
    if star(ind, outd):
        return "fan_in"
    if (
        h.number_of_edges() == n - 1
        and all(outd[v] <= 1 and ind[v] <= 1 for v in h)
        and nx.is_weakly_connected(h)
    ):
        return "chain"
    return "mixed"


def laundering_components(src: np.ndarray, dst: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Weakly connected components of the laundering-edge graph.

    Returns ``comp_id`` per row (-1 where ``y == 0``) and the typology of each
    component. Components are numbered by their first row in table order.
    """
    pos = np.flatnonzero(y == 1)
    comp_id = np.full(len(y), -1, dtype=np.int32)
    g = _laundering_digraph(src[pos], dst[pos])
    node_comp: dict[int, int] = {}
    comps = list(nx.weakly_connected_components(g))
    for k, nodes in enumerate(comps):
        for v in nodes:
            node_comp[v] = k
    raw_ids = np.array([node_comp[s] for s in src[pos].tolist()], dtype=np.int64)
    # renumber by first appearance
    _, first = np.unique(raw_ids, return_index=True)
    order = np.argsort(first)
    remap = np.empty(len(comps), dtype=np.int32)
    remap[np.unique(raw_ids)[order]] = np.arange(len(order), dtype=np.int32)
    comp_id[pos] = remap[raw_ids]
    typ = [""] * len(comps)
    for k, nodes in enumerate(comps):
        typ[remap[k]] = classify_typology(g.subgraph(nodes))
    return comp_id, typ


def pair_ids(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    lo, hi = np.minimum(src, dst).astype(np.int64), np.maximum(src, dst).astype(np.int64)
    key = lo * (int(max(src.max(), dst.max())) + 1) + hi
    _, inv = np.unique(key, return_inverse=True)
    return inv.astype(np.int32)


def split_labels(n: int) -> np.ndarray:
    """First 60% train, next 20% val, last 20% test, by position."""
    n_train = int(n * SPLIT_FRACTIONS[0])
    n_val = int(n * (SPLIT_FRACTIONS[0] + SPLIT_FRACTIONS[1]))
    out = np.empty(n, dtype=object)
    out[:n_train], out[n_train:n_val], out[n_val:] = SPLITS
    return out


# --------------------------------------------------------------------------- tables


def build_tx_frame(
    raw: pd.DataFrame,
    acc_index: dict[str, int],
    bank_index: dict[str, int],
    ts_format: str = "%Y-%m-%d %H:%M:%S",
    injected_defined: bool = True,
    from_key: str = "From Account",
    to_key: str = "To Account",
) -> pd.DataFrame:
    """Turn the raw string frame into the canonical transaction table (no I/O).

    ``injected_defined=False`` (AMLWorld) sets ``injected`` to False everywhere: the
    decimal-places definition is a TransXion property and is undefined elsewhere.
    ``from_key`` / ``to_key`` name the columns whose values index ``acc_index``.
    """
    ts = pd.to_datetime(raw["Timestamp"], format=ts_format).astype("datetime64[s]")
    order = np.lexsort((raw["raw_row"].to_numpy(), ts.to_numpy()))
    raw = raw.iloc[order].reset_index(drop=True)
    ts = ts.iloc[order].reset_index(drop=True)

    paid_str = raw["Amount Paid"]
    injected = (decimal_places(paid_str) > 2) if injected_defined else np.zeros(len(raw), dtype=bool)
    amount_raw = paid_str.astype(np.float64).to_numpy()
    amount_recv_raw = raw["Amount Received"].astype(np.float64).to_numpy()

    t0 = ts.iloc[0].floor("D")
    ts_min = ((ts - t0).dt.total_seconds() // 60).astype(np.int32)

    src = raw[from_key].map(acc_index).to_numpy(np.int32)
    dst = raw[to_key].map(acc_index).to_numpy(np.int32)
    y = raw["Is Laundering"].astype(np.int8).to_numpy()
    comp_id, typ = laundering_components(src, dst, y)
    typology = np.where(comp_id >= 0, np.asarray(typ, dtype=object)[np.maximum(comp_id, 0)], "")

    df = pd.DataFrame({
        "row_id": np.arange(len(raw), dtype=np.int32),
        "raw_row": raw["raw_row"].to_numpy(np.int32),
        "ts": ts.to_numpy(),
        "ts_min": ts_min.to_numpy(),
        "src": src,
        "dst": dst,
        "src_bank": raw["From Bank"].map(bank_index).to_numpy(np.int16),
        "dst_bank": raw["To Bank"].map(bank_index).to_numpy(np.int16),
        "amount_raw": amount_raw,
        "amount_recv_raw": amount_recv_raw,
        "amount": np.round(amount_raw, 2),
        "pay_cur": pd.Categorical(raw["Payment Currency"]),
        "recv_cur": pd.Categorical(raw["Receiving Currency"]),
        "fmt": pd.Categorical(raw["Payment Format"]),
        "y": y,
        "injected": injected,
        "zero_fee": amount_recv_raw == amount_raw,
        "split": pd.Categorical(split_labels(len(raw)), categories=list(SPLITS)),
        "pair_id": pair_ids(src, dst),
        "comp_id": comp_id,
        "typology": pd.Categorical(typology, categories=["", *TYPOLOGIES]),
    })
    if df[["src", "dst", "src_bank", "dst_bank"]].isna().any().any():
        raise ValueError("unmapped account or bank")
    return df


def build_accounts_frame(
    acc_names: list[str], persons: pd.DataFrame, merchants: pd.DataFrame, bank_index: dict[str, int]
) -> pd.DataFrame:
    """Accounts table for accounts appearing in the transaction table."""
    merchants = merchants.drop_duplicates("bank_account_number", keep="first")
    p = persons.set_index("bank_account_number")
    m = merchants.set_index("bank_account_number")
    acc = pd.DataFrame({"acc": np.arange(len(acc_names), dtype=np.int32), "acc_name": acc_names})
    acc["is_merchant"] = acc["acc_name"].isin(m.index)
    in_person = acc["acc_name"].isin(p.index)
    if (acc["is_merchant"] & in_person).any():
        raise ValueError("account listed as both person and merchant")
    if not (acc["is_merchant"] | in_person).all():
        raise ValueError("account with no profile")
    bank_str = acc["acc_name"].map(p["bank"]).fillna(acc["acc_name"].map(m["bank"]))
    acc["bank"] = bank_str.map(bank_index).astype(np.int16)
    acc["age"] = pd.to_numeric(acc["acc_name"].map(p["person_age"])).astype("Int16")
    for out, col in [("education", "person_education"), ("gender", "person_gender"),
                     ("marital", "person_marital_status"), ("occupation", "person_occupation")]:
        acc[out] = acc["acc_name"].map(p[col]).astype("category")
    acc["m_type"] = acc["acc_name"].map(m["type"]).astype("category")
    acc["m_capital"] = pd.to_numeric(acc["acc_name"].map(m["registered_capital"]))
    acc["m_industry"] = acc["acc_name"].map(m["industry"]).astype("category")
    acc["m_status"] = acc["acc_name"].map(m["operating_status"]).astype("category")
    acc["m_est_date"] = pd.to_datetime(acc["acc_name"].map(m["establishment_date"]), format="%Y/%m/%d")
    acc["m_legal_rep"] = acc["acc_name"].map(m["legal_representative_id"]).astype("string")
    return acc


PROFILE_CATEGORICALS = ("education", "gender", "marital", "occupation", "m_type", "m_industry", "m_status")


def profile_matrix(acc: pd.DataFrame, ref_date: pd.Timestamp) -> tuple[np.ndarray, dict]:
    """Static profile vector ``P(acc)``.

    One-hot categoricals over all accounts, ``age/100``, standardised
    ``log1p(m_capital)`` (merchant statistics), merchant age in years / 50, and
    ``is_merchant``. Missing values (the other account type) are 0.
    """
    cols: list[str] = []
    blocks: list[np.ndarray] = []
    for c in PROFILE_CATEGORICALS:
        cats = sorted(acc[c].dropna().astype(str).unique())
        vals = acc[c].astype("string")
        for cat in cats:
            blocks.append((vals == cat).fillna(False).to_numpy(np.float32))
            cols.append(f"{c}={cat}")
    blocks.append((acc["age"].astype("float64").fillna(0.0) / 100).to_numpy(np.float32))
    cols.append("age/100")
    logcap = np.log1p(acc["m_capital"])
    mu, sd = float(logcap.mean()), float(logcap.std(ddof=0))
    blocks.append(((logcap - mu) / sd).fillna(0.0).to_numpy(np.float32))
    cols.append("log1p_m_capital_std")
    years = (ref_date - acc["m_est_date"]).dt.days / 365.25
    blocks.append((years / 50).fillna(0.0).to_numpy(np.float32))
    cols.append("m_age_years/50")
    blocks.append(acc["is_merchant"].to_numpy(np.float32))
    cols.append("is_merchant")
    mat = np.stack(blocks, axis=1).astype(np.float32)
    meta = {
        "dim": int(mat.shape[1]),
        "columns": cols,
        "log1p_m_capital_mean": mu,
        "log1p_m_capital_std": sd,
        "ref_date": str(ref_date.date()),
        "fitted_on": "all accounts (static metadata, not labels)",
    }
    return mat, meta


def build_amlworld_tx_table(dataset: str = "amlworld", root: Path = REPO_ROOT) -> dict[str, Path]:
    """Build ``tx.parquet`` and ``accounts.parquet`` for AMLWorld.

    The file has the header ``Account`` twice, so it is read positionally. An account
    is identified by ``(bank, account string)``; the same account string occurs under
    two banks for a handful of accounts. No profiles exist, so ``accounts.parquet`` holds
    ``acc``, ``acc_name`` (``<bank>_<account>``), ``is_merchant`` (False) and ``bank``;
    there is no ``profile.npy`` (``P(acc)`` is empty).
    """
    paths = DATASETS[dataset]
    raw = read_tx_csv(paths.tx_csv)
    raw["from_key"] = raw["From Bank"] + "_" + raw["From Account"]
    raw["to_key"] = raw["To Bank"] + "_" + raw["To Account"]
    acc_names = sorted(set(raw["from_key"]) | set(raw["to_key"]))
    acc_index = {a: i for i, a in enumerate(acc_names)}
    banks = sorted(set(raw["From Bank"]) | set(raw["To Bank"]))
    bank_index = {b: i for i, b in enumerate(banks)}

    tx = build_tx_frame(raw, acc_index, bank_index, ts_format=paths.ts_format,
                        injected_defined=False, from_key="from_key", to_key="to_key")
    del raw
    acc = pd.DataFrame({
        "acc": np.arange(len(acc_names), dtype=np.int32),
        "acc_name": acc_names,
        "is_merchant": np.zeros(len(acc_names), dtype=bool),
        "bank": pd.Series(acc_names).str.split("_", n=1).str[0].map(bank_index).astype(np.int16),
    })
    out = artifacts_dir(dataset, root)
    out.mkdir(parents=True, exist_ok=True)
    files = {"tx": out / "tx.parquet", "accounts": out / "accounts.parquet", "banks": out / "banks.json"}
    tx.to_parquet(files["tx"], index=False)
    acc.to_parquet(files["accounts"], index=False)
    files["banks"].write_text(json.dumps(banks), encoding="utf-8")
    return files


def build_tx_table(dataset: str = "transxion", root: Path = REPO_ROOT) -> dict[str, Path]:
    """Build ``tx.parquet``, ``accounts.parquet``, ``profile.npy`` and ``profile_meta.json``."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; known: {sorted(DATASETS)}")
    if not DATASETS[dataset].has_profiles:
        return build_amlworld_tx_table(dataset, root)
    paths = DATASETS[dataset]
    raw = read_tx_csv(paths.tx_csv)
    persons = pd.read_csv(paths.person_csv, dtype=str, keep_default_na=False)
    merchants = pd.read_csv(paths.merchant_csv, dtype=str, keep_default_na=False)

    acc_names = sorted(set(raw["From Account"]) | set(raw["To Account"]))
    acc_index = {a: i for i, a in enumerate(acc_names)}
    banks = sorted(set(raw["From Bank"]) | set(raw["To Bank"]) | set(persons["bank"]) | set(merchants["bank"]))
    bank_index = {b: i for i, b in enumerate(banks)}

    tx = build_tx_frame(raw, acc_index, bank_index)
    del raw
    acc = build_accounts_frame(acc_names, persons, merchants, bank_index)
    prof, meta = profile_matrix(acc, ref_date=pd.Timestamp(tx["ts"].iloc[0]).floor("D"))
    meta["n_accounts"] = len(acc)
    meta["banks"] = banks

    out = artifacts_dir(dataset, root)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "tx": out / "tx.parquet",
        "accounts": out / "accounts.parquet",
        "profile": out / "profile.npy",
        "profile_meta": out / "profile_meta.json",
    }
    tx.to_parquet(files["tx"], index=False)
    acc.to_parquet(files["accounts"], index=False)
    np.save(files["profile"], prof)
    files["profile_meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return files


def load_tx(dataset: str = "transxion", columns: list[str] | None = None, root: Path = REPO_ROOT) -> pd.DataFrame:
    return pd.read_parquet(artifacts_dir(dataset, root) / "tx.parquet", columns=columns)


def load_accounts(dataset: str = "transxion", root: Path = REPO_ROOT) -> pd.DataFrame:
    return pd.read_parquet(artifacts_dir(dataset, root) / "accounts.parquet")


def base_dataset(dataset: str) -> str:
    """``transxion_edit/b1_s0`` (edited tables of the stress test) -> ``transxion``; other names are returned unchanged."""
    head = dataset.split("/", 1)[0]
    return head[: -len("_edit")] if head.endswith("_edit") else dataset


def has_profiles(dataset: str) -> bool:
    return DATASETS[base_dataset(dataset)].has_profiles


def load_profile(dataset: str, n_acc: int, root: Path = REPO_ROOT) -> np.ndarray:
    """``P(acc)`` of shape ``(n_acc, P)``.

    Datasets without profiles (AMLWorld) have an empty ``P(acc)``; models receive one constant
    column instead of a zero-width matrix, which is a learned constant node embedding (same
    function class, and it avoids zero-width linear layers).
    """
    p = artifacts_dir(dataset, root) / "profile.npy"
    if p.exists():
        return np.load(p)
    if has_profiles(dataset):
        raise FileNotFoundError(p)
    return np.ones((n_acc, 1), dtype=np.float32)


def reference_counts(tx: pd.DataFrame, acc: pd.DataFrame) -> dict:
    """Counts comparable to :data:`REFERENCE_TRANSXION`."""
    by_split = tx.groupby("split", observed=False)
    return {
        "rows": len(tx),
        "positives": int(tx["y"].sum()),
        "injected": int(tx["injected"].sum()),
        "positives_not_injected": int(((tx["y"] == 1) & ~tx["injected"]).sum()),
        "positives_per_split": {k: int(v) for k, v in by_split["y"].sum().items()},
        "injected_per_split": {k: int(v) for k, v in by_split["injected"].sum().items()},
        "accounts": len(acc),
        "persons": int((~acc["is_merchant"]).sum()),
        "merchants": int(acc["is_merchant"].sum()),
        "components": int(tx["comp_id"].max() + 1),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build canonical tx/accounts tables.")
    ap.add_argument("--dataset", default="transxion")
    args = ap.parse_args(argv)
    files = build_tx_table(args.dataset)
    for k, v in files.items():
        print(f"{k:13s} {v}")
    tx, acc = load_tx(args.dataset), load_accounts(args.dataset)
    counts = reference_counts(tx, acc)
    print(json.dumps(counts, indent=2))
    if args.dataset == "transxion":
        diff = {k: (counts[k], v) for k, v in REFERENCE_TRANSXION.items() if counts[k] != v}
        print("reference check:", "OK" if not diff and counts["positives_not_injected"] == 0 else diff)


if __name__ == "__main__":
    main()
