"""Account text: every account has text, no label words, text uses train rows only."""

import numpy as np
import pandas as pd
import pytest

from amlgnn import text

BANNED = ("launder", "inject", "suspicious", "fraud", "illicit", "label", "anomal")


def synth(n_tx: int = 600, n_acc: int = 30, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    is_m = np.arange(n_acc) >= 24
    acc = pd.DataFrame({
        "acc": np.arange(n_acc, dtype=np.int32),
        "is_merchant": is_m,
        "age": pd.array([None if m else int(rng.integers(20, 70)) for m in is_m], dtype="Int16"),
        "education": pd.Categorical([None if m else "Bachelor's Degree" for m in is_m]),
        "gender": pd.Categorical([None if m else "Female" for m in is_m]),
        "marital": pd.Categorical([None if m else "Married" for m in is_m]),
        "occupation": pd.Categorical([None if m else "Teacher" for m in is_m]),
        "m_type": pd.Categorical(["Small" if m else None for m in is_m]),
        "m_capital": [1.5e6 if m else np.nan for m in is_m],
        "m_industry": pd.Categorical(["Retail" if m else None for m in is_m]),
        "m_status": pd.Categorical(["Active" if m else None for m in is_m]),
        "m_est_date": pd.to_datetime(["2001-05-01" if m else None for m in is_m]),
    })
    src = rng.integers(0, 24, n_tx)
    dst = rng.integers(0, n_acc, n_tx)
    dst = np.where(dst == src, (dst + 1) % n_acc, dst)
    split = np.array(["train"] * int(0.6 * n_tx) + ["val"] * int(0.2 * n_tx))
    split = np.concatenate([split, ["test"] * (n_tx - len(split))])
    tx = pd.DataFrame({
        "split": pd.Categorical(split, categories=["train", "val", "test"]),
        "src": src.astype(np.int32), "dst": dst.astype(np.int32),
        "amount": np.round(rng.lognormal(4, 1, n_tx), 2),
        "fmt": pd.Categorical(rng.choice(["Cash", "Transfer", "Credit Card", "ACH"], n_tx)),
        "ts_min": np.sort(rng.integers(0, 90 * 1440, n_tx)).astype(np.int32),
        "y": rng.integers(0, 2, n_tx).astype(np.int8),
        "injected": rng.integers(0, 2, n_tx).astype(bool),
    })
    return tx, acc


def test_every_account_has_clean_text():
    tx, acc = synth()
    t = text.describe_all(tx, acc)
    assert len(t) == len(acc) and (t["text"].str.len() > 0).all() and (t["text_profile"].str.len() > 0).all()
    low = t["text"].str.lower()
    for w in BANNED:
        assert not low.str.contains(w).any(), w
    assert all(a.startswith(b) for a, b in zip(t["text"], t["text_profile"]))


def test_train_only_and_label_blind():
    tx, acc = synth()
    full = text.describe_all(tx, acc)
    train_only = text.describe_all(tx[tx["split"] == "train"].reset_index(drop=True), acc)
    assert full.equals(train_only)  # val/test rows removed: identical text
    flipped = tx.assign(y=1 - tx["y"], injected=~tx["injected"])
    assert text.describe_all(flipped, acc).equals(full)  # labels never read
    changed = tx.copy()
    changed.loc[changed["split"] != "train", "amount"] *= 1000
    assert text.describe_all(changed, acc).equals(full)


def test_account_without_train_events_gets_profile_only():
    tx, acc = synth()
    tx = tx[~tx["src"].isin([0]) & ~tx["dst"].isin([0])]
    t = text.describe_all(tx, acc).set_index("acc")
    assert t.loc[0, "text"] == t.loc[0, "text_profile"]


def test_sentences_follow_template():
    tx, acc = synth()
    t = text.describe_all(tx, acc).set_index("acc")
    assert t.loc[24, "text_profile"] == "A Small Retail merchant, Active, established 2001, registered capital 1,500,000 CNY."
    assert "distinct payers" in t.loc[24, "text"]
    person = t.loc[0, "text"]
    assert person.startswith("A ") and "-year-old married female teacher with bachelor's degree education." in person
    assert "In a typical month this account makes" in person


def test_pca_shape():
    emb = np.random.default_rng(0).normal(size=(100, 64)).astype(np.float32)
    red, var = text.reduce_pca(emb, dim=8)
    assert red.shape == (100, 8) and red.dtype == np.float32 and 0 < var <= 1


def test_embedding_model_available():
    e = text.embed_texts(["a test sentence", "a test sentence"], text.DEFAULT_MODEL)
    assert e.shape == (2, 384) and np.allclose(e[0], e[1])
