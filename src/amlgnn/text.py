"""Account descriptions and text embeddings.

``describe_account`` writes one English paragraph per account from the static profile and
**train-split** behaviour only. Only SANITISED columns are read (``amount``, ``ts_min``);
``y``, ``injected`` and every raw column are never touched. A paragraph has two parts: the
profile sentence and the behaviour sentence. ``profile_only=True`` keeps the first part, used
for the ``edmsgnn_sem_profile`` ablation.

Outputs under ``artifacts/<dataset>/``: ``account_text.parquet`` (``acc``, ``text``,
``text_profile``), ``text_emb.npy`` and ``text_emb_profile.npy`` (accounts x 32, float32) and
``text_meta.json``.

Run: ``uv run python -m amlgnn.text --dataset transxion``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from amlgnn.config import REPO_ROOT
from amlgnn.data import artifacts_dir, load_accounts, load_tx

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ALT_MODEL = "BAAI/bge-small-en-v1.5"
EMB_DIM = 32
MIN_PER_MONTH = 60 * 24 * 30.4375
TX_COLS = ["split", "src", "dst", "amount", "fmt", "ts_min"]  # the only tx columns read here


# --------------------------------------------------------------------------- statistics


def _top_k(df: pd.DataFrame, key: str, cat: str, k: int) -> dict[int, list[str]]:
    """Most frequent ``cat`` values per ``key`` (ties broken alphabetically)."""
    counts = df.groupby([key, cat], observed=True).size().reset_index(name="n")
    counts[cat] = counts[cat].astype(str)
    counts = counts.sort_values([key, "n", cat], ascending=[True, False, True])
    top = counts.groupby(key).head(k)
    return {int(a): g[cat].tolist() for a, g in top.groupby(key)}


def _hour_band(ts_min: pd.Series) -> pd.Series:
    """Start hour of the 3-hour band (0, 3, ..., 21); ``ts_min`` counts from midnight of day 0."""
    return ((ts_min % 1440) // 180) * 3


def _band_text(start: int) -> str:
    return f"between {start:02d}:00 and {(start + 3) % 24:02d}:00"


def account_stats(tx: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    """Per-account behaviour statistics from train rows only, indexed by ``acc``."""
    tr = tx.loc[tx["split"] == "train", TX_COLS].copy()
    months = max((tr["ts_min"].max() - tr["ts_min"].min()) / MIN_PER_MONTH, 1.0)
    is_m = accounts.set_index("acc")["is_merchant"]
    industry = accounts.set_index("acc")["m_industry"].astype(object)
    tr["dst_merchant"] = is_m.reindex(tr["dst"]).to_numpy()
    tr["fmt"] = tr["fmt"].astype(str)

    out_g = tr.groupby("src")
    in_g = tr.groupby("dst")
    st = pd.DataFrame(index=pd.Index(accounts["acc"].to_numpy(), name="acc"))
    st["out_count"] = out_g.size()
    st["out_median"] = out_g["amount"].median()
    st["share_merchant"] = out_g["dst_merchant"].mean()
    st["in_count"] = in_g.size()
    st["in_median"] = in_g["amount"].median()
    st["n_payers"] = in_g["src"].nunique()
    st[["out_count", "in_count", "n_payers"]] = st[["out_count", "in_count", "n_payers"]].fillna(0).astype(int)
    st["per_month_out"] = st["out_count"] / months
    st["per_month_in"] = st["in_count"] / months

    top_fmt = _top_k(tr, "src", "fmt", 1)
    st["top_fmt"] = pd.Series({a: v[0] for a, v in top_fmt.items()})
    m_tr = tr.loc[tr["dst_merchant"].astype(bool)].copy()
    m_tr["industry"] = industry.reindex(m_tr["dst"]).to_numpy()
    top_ind = _top_k(m_tr.dropna(subset=["industry"]), "src", "industry", 2)
    st["top_industries"] = pd.Series({a: " and ".join(v) for a, v in top_ind.items()})

    # activity over both roles
    ev = pd.concat([
        pd.DataFrame({"acc": tr["src"].to_numpy(), "band": _hour_band(tr["ts_min"]).to_numpy()}),
        pd.DataFrame({"acc": tr["dst"].to_numpy(), "band": _hour_band(tr["ts_min"]).to_numpy()}),
    ])
    bc = ev.groupby(["acc", "band"]).size().reset_index(name="n").sort_values(["acc", "n", "band"], ascending=[True, False, True])
    st["top_hour_band"] = bc.groupby("acc").head(1).set_index("acc")["band"].map(_band_text)
    return st


# --------------------------------------------------------------------------- sentences


def _count(x: float) -> int:
    """Payments per typical month: rounded, but at least 1 when the account has any."""
    return max(1, int(round(x)))


def _pay(n: int, adj: str = "") -> str:
    return f"{n} {adj}payment" + ("" if n == 1 else "s")


def _money(x: float) -> str:
    return f"{x:,.0f}"


def _isna(v) -> bool:
    return v is None or (not isinstance(v, str) and bool(pd.isna(v)))


def profile_sentence(acc: pd.Series) -> str:
    if acc["is_merchant"]:
        parts = ["A"]
        for c in ("m_type", "m_industry"):
            if not _isna(acc[c]):
                parts.append(str(acc[c]))
        s = " ".join(parts) + " merchant"
        if not _isna(acc["m_status"]):
            s += f", {acc['m_status']}"
        if not _isna(acc["m_est_date"]):
            s += f", established {pd.Timestamp(acc['m_est_date']).year}"
        if not _isna(acc["m_capital"]):
            s += f", registered capital {_money(float(acc['m_capital']))} CNY"
        return s + "."
    parts = []
    if not _isna(acc["age"]):
        parts.append(f"{int(acc['age'])}-year-old")
    parts += [str(acc[c]).lower() for c in ("marital", "gender") if not _isna(acc[c])]
    if not _isna(acc["occupation"]):
        parts.append(str(acc["occupation"]).lower())
    s = "A " + " ".join(parts) if parts else "A person"
    if not _isna(acc["education"]):
        s += f" with {str(acc['education']).lower()} education"
    return s + "."


def behaviour_sentence(acc: pd.Series, st: pd.Series | None) -> str:
    if st is None:
        return ""
    clauses: list[str] = []
    n_out, n_in = int(st["out_count"]), int(st["in_count"])
    if acc["is_merchant"]:
        if n_in:
            c = f"In a typical month it receives {_pay(_count(st['per_month_in']))} (median {_money(st['in_median'])} CNY) from {int(st['n_payers'])} distinct payers"
            if n_out:
                c += f" and makes {_pay(_count(st['per_month_out']), 'outgoing ')} (median {_money(st['out_median'])} CNY)"
            clauses.append(c + ".")
        elif n_out:
            clauses.append(f"In a typical month it makes {_pay(_count(st['per_month_out']), 'outgoing ')} (median {_money(st['out_median'])} CNY).")
        return " ".join(clauses)
    if n_out:
        c = f"In a typical month this account makes {_pay(_count(st['per_month_out']))} (median {_money(st['out_median'])} CNY"
        c += f", mostly by {st['top_fmt']})" if not _isna(st["top_fmt"]) else ")"
        if n_in:
            c += f" and receives {_pay(_count(st['per_month_in']))} (median {_money(st['in_median'])} CNY)"
        clauses.append(c + ".")
        c = f"It pays {100 * st['share_merchant']:.0f}% of the time to merchants"
        if not _isna(st["top_industries"]):
            c += f", mainly in {st['top_industries']}"
        clauses.append(c + ".")
    elif n_in:
        clauses.append(f"In a typical month this account receives {_pay(_count(st['per_month_in']))} (median {_money(st['in_median'])} CNY).")
    if (n_out or n_in) and not _isna(st["top_hour_band"]):
        clauses.append(f"It is most active {st['top_hour_band']}.")
    return " ".join(clauses)


def describe_account(acc: pd.Series, st: pd.Series | None = None, profile_only: bool = False) -> str:
    """One paragraph for one account. ``st`` is its row of :func:`account_stats` (None = no train events)."""
    first = profile_sentence(acc)
    if profile_only:
        return first
    rest = behaviour_sentence(acc, st)
    return f"{first} {rest}".strip()


def describe_all(tx: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    """``acc``, ``text``, ``text_profile`` for every account (train-split behaviour only)."""
    st = account_stats(tx, accounts)
    rows = []
    for _, a in accounts.iterrows():
        s = st.loc[a["acc"]]
        has = (s["out_count"] + s["in_count"]) > 0
        rows.append((int(a["acc"]), describe_account(a, s if has else None), describe_account(a, profile_only=True)))
    return pd.DataFrame(rows, columns=["acc", "text", "text_profile"])


# --------------------------------------------------------------------------- embeddings


def embed_texts(texts: list[str], model_name: str = DEFAULT_MODEL, batch_size: int = 256, device: str | None = None) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    uniq, inv = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
    emb = model.encode(uniq.tolist(), batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    return emb[inv].astype(np.float32)


def reduce_pca(emb: np.ndarray, dim: int = EMB_DIM, seed: int = 0) -> tuple[np.ndarray, float]:
    """PCA fitted on all account embeddings; returns the reduced matrix and explained variance."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=dim, random_state=seed)
    out = pca.fit_transform(emb).astype(np.float32)
    return out, float(pca.explained_variance_ratio_.sum())


def build(dataset: str = "transxion", model_name: str = DEFAULT_MODEL, root: Path = REPO_ROOT, embed: bool = True) -> dict[str, Path]:
    tx = load_tx(dataset, columns=TX_COLS, root=root)
    accounts = load_accounts(dataset, root=root)
    out = artifacts_dir(dataset, root)
    texts = describe_all(tx, accounts)
    files = {"text": out / "account_text.parquet"}
    texts.to_parquet(files["text"], index=False)
    if embed:
        meta: dict = {"model": model_name, "dim": EMB_DIM, "pca": "fitted on all account embeddings", "n_accounts": len(texts)}
        for name, col in (("text_emb", "text"), ("text_emb_profile", "text_profile")):
            reduced, var = reduce_pca(embed_texts(texts[col].tolist(), model_name))
            np.save(out / f"{name}.npy", reduced)
            files[name] = out / f"{name}.npy"
            meta[f"{name}_explained_variance"] = var
        files["meta"] = out / "text_meta.json"
        files["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return files


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Account text and embeddings.")
    ap.add_argument("--dataset", default="transxion")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"alternative: {ALT_MODEL}")
    ap.add_argument("--no-embed", action="store_true", help="write account_text.parquet only")
    args = ap.parse_args(argv)
    for k, v in build(args.dataset, args.model, embed=not args.no_embed).items():
        print(f"{k:18s} {v}")


if __name__ == "__main__":
    main()
