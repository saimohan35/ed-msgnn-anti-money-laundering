"""Account-event and pair-event index structures.

Each transaction yields one sender event and one receiver event on its two
accounts (``AccountEvents``) and one event on its unordered pair
(``PairEvents``). Events are stored CSR-style, sorted by ``(group, time key,
tie key)``. The tie key is ``row_id`` in the RAW view. In the SANITISED view it
is a seeded hash of ``row_id``, because ``row_id`` follows second-level order
and must not decide the order of events inside one minute; ``last_k`` returns, vectorised over a batch, the k most recent events
of a group with time key strictly smaller than the query key (events
in the same time-key unit are invisible to each other).

Neither ``y`` nor ``injected`` is read here.

Run: ``uv run python -m amlgnn.sequences --dataset transxion --view SANITISED``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from amlgnn.data import artifacts_dir, load_tx
from amlgnn.evaluate import _tie_key
from amlgnn.features import time_key

BIG = np.int64(1) << 32
ROLE_SENDER, ROLE_RECEIVER = 0, 1


def tie_key(row: np.ndarray, view: str) -> np.ndarray:
    """Order of events that share a time key: file order in RAW, a label-free hash in SANITISED."""
    row = np.asarray(row)
    if view == "RAW":
        return row.astype(np.uint64)
    if view == "SANITISED":
        return _tie_key(row)
    raise ValueError(f"unknown view {view!r}")


@dataclass
class EventIndex:
    """CSR event lists. ``indptr`` has ``n_groups + 1`` entries; flat arrays are aligned.

    ``role`` is 0/1 (sender/receiver for accounts; direction flag for pairs),
    ``counterparty`` is the other account (accounts) or the transaction's
    receiver (pairs).
    """

    indptr: np.ndarray
    row_id: np.ndarray
    time_key: np.ndarray
    role: np.ndarray
    counterparty: np.ndarray
    _keys: np.ndarray | None = None

    @property
    def n_groups(self) -> int:
        return len(self.indptr) - 1

    @property
    def keys(self) -> np.ndarray:
        """``group * 2^32 + time key``, globally sorted (built lazily)."""
        if self._keys is None:
            g = np.repeat(np.arange(self.n_groups, dtype=np.int64), np.diff(self.indptr))
            self._keys = g * BIG + self.time_key.astype(np.int64)
        return self._keys

    def last_k(self, group: np.ndarray, tk: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Positions of the ``k`` most recent events of ``group`` strictly before ``tk``.

        Returns ``(pos, n)``: ``pos`` is ``(B, k)`` indices into the flat arrays,
        oldest first within the valid tail, padded with -1 on the left; ``n`` is
        the number of valid entries per query.
        """
        group = np.asarray(group, dtype=np.int64)
        tk = np.asarray(tk, dtype=np.int64)
        end = np.searchsorted(self.keys, group * BIG + np.maximum(tk, 0), side="left")
        start = np.maximum(end - k, self.indptr[group])
        n = (end - start).astype(np.int64)
        pos = end[:, None] - k + np.arange(k)[None, :]
        pos = np.where(pos >= start[:, None], pos, -1)
        return pos, n

    def restrict(self, role: int) -> EventIndex:
        """Sub-index holding only events with the given role."""
        mask = self.role == role
        g = np.repeat(np.arange(self.n_groups), np.diff(self.indptr))[mask]
        indptr = np.concatenate([[0], np.cumsum(np.bincount(g, minlength=self.n_groups))]).astype(np.int64)
        return EventIndex(indptr, self.row_id[mask], self.time_key[mask], self.role[mask], self.counterparty[mask])


def _build(group: np.ndarray, tk: np.ndarray, row: np.ndarray, role: np.ndarray,
           cp: np.ndarray, n_groups: int, view: str) -> EventIndex:
    order = np.lexsort((tie_key(row, view), tk, group))
    g = group[order]
    indptr = np.concatenate([[0], np.cumsum(np.bincount(g, minlength=n_groups))]).astype(np.int64)
    return EventIndex(indptr, row[order].astype(np.int32), tk[order].astype(np.int64),
                      role[order].astype(np.int8), cp[order].astype(np.int32))


def build_account_events(src: np.ndarray, dst: np.ndarray, tk: np.ndarray, n_acc: int,
                         view: str = "SANITISED") -> EventIndex:
    """Two events per transaction (sender view, receiver view)."""
    n = len(src)
    row = np.arange(n, dtype=np.int32)
    group = np.concatenate([src, dst]).astype(np.int64)
    return _build(group, np.tile(tk, 2).astype(np.int64), np.tile(row, 2),
                  np.repeat(np.array([ROLE_SENDER, ROLE_RECEIVER], dtype=np.int8), n),
                  np.concatenate([dst, src]), n_acc, view)


def build_pair_events(src: np.ndarray, dst: np.ndarray, pair: np.ndarray, tk: np.ndarray,
                      view: str = "SANITISED") -> EventIndex:
    """One event per transaction; ``role`` = 0 if ``src <= dst`` else 1."""
    n = len(src)
    return _build(pair.astype(np.int64), tk.astype(np.int64), np.arange(n, dtype=np.int32),
                  (src > dst).astype(np.int8), dst, int(pair.max()) + 1 if n else 0, view)


# --------------------------------------------------------------------------- wrappers


class AccountEvents(EventIndex):
    """Per-account events, plus ``last_k(account, time_key, k)``."""

    @classmethod
    def build(cls, tx: pd.DataFrame, view: str = "SANITISED", n_acc: int | None = None) -> AccountEvents:
        tk, _ = time_key(tx, view)
        n_acc = n_acc if n_acc is not None else int(max(tx["src"].max(), tx["dst"].max())) + 1
        ix = build_account_events(tx["src"].to_numpy(), tx["dst"].to_numpy(), tk, n_acc, view)
        return cls(**{f: getattr(ix, f) for f in ("indptr", "row_id", "time_key", "role", "counterparty")})

    def save(self, path: Path) -> None:
        np.savez(path, indptr=self.indptr, row_id=self.row_id, time_key=self.time_key,
                 role=self.role, counterparty=self.counterparty)

    @classmethod
    def load(cls, path: Path) -> AccountEvents:
        z = np.load(path)
        return cls(z["indptr"], z["row_id"], z["time_key"], z["role"], z["counterparty"])


class PairEvents(AccountEvents):
    """Per-pair events, plus ``last_k_pair(pair_id, time_key, k)``."""

    @classmethod
    def build(cls, tx: pd.DataFrame, view: str = "SANITISED", n_acc: int | None = None) -> PairEvents:
        tk, _ = time_key(tx, view)
        ix = build_pair_events(tx["src"].to_numpy(), tx["dst"].to_numpy(), tx["pair_id"].to_numpy(), tk, view)
        return cls(**{f: getattr(ix, f) for f in ("indptr", "row_id", "time_key", "role", "counterparty")})

    def last_k_pair(self, pair_id: np.ndarray, tk: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        return self.last_k(pair_id, tk, k)


def last_k(ev: EventIndex, account: np.ndarray, tk: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    return ev.last_k(account, tk, k)


def last_k_pair(ev: EventIndex, pair_id: np.ndarray, tk: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    return ev.last_k(pair_id, tk, k)


def acc_events_path(dataset: str, view: str) -> Path:
    # time keys differ by view, so the view is part of the file name for RAW
    name = "acc_events.npz" if view == "SANITISED" else f"acc_events_{view}.npz"
    return artifacts_dir(dataset) / name


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="transxion")
    ap.add_argument("--view", default="SANITISED", choices=["SANITISED", "RAW"])
    a = ap.parse_args(argv)
    tx = load_tx(a.dataset, columns=["src", "dst", "ts", "ts_min", "pair_id"])
    ev = AccountEvents.build(tx, a.view)
    path = acc_events_path(a.dataset, a.view)
    ev.save(path)
    pe = PairEvents.build(tx, a.view)
    pe.save(path.with_name(path.name.replace("acc_events", "pair_events")))
    print(f"wrote {path} ({len(ev.row_id):,} account events, {pe.n_groups:,} pairs)")


if __name__ == "__main__":
    main()
