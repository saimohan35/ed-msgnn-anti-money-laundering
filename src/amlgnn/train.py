"""Generic neural training loop.

AdamW (lr from config, weight decay 1e-4), gradient clip 1.0, mixed precision on GPU, up to 40 epochs, early
stopping with patience 6 on ``val_sub_ap`` (restore best weights), focal loss (gamma 2, alpha_pos 0.75) unless a
run says otherwise. Epoch composition and the validation subset come from ``amlgnn.inputs`` (one scheme
shared by every neural baseline). After training, full-split inference writes the common prediction format.

A model is any ``nn.Module`` whose ``forward(batch: dict[str, Tensor]) -> logits (B,)``. ``make_batch(rows)``
builds the CPU tensors for a block of seed rows; it never sees labels. Labels are used here only for the loss
and for ``val_sub_ap`` on the fixed validation subset.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

from amlgnn.inputs import TrainPlan, epoch_batches
from amlgnn.models.layers import focal_loss

MakeBatch = Callable[[np.ndarray], dict]


@dataclass
class FitConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    clip: float = 1.0
    max_epochs: int = 40
    patience: int = 6
    batch_size: int = 256
    eval_batch: int = 512
    gamma: float = 2.0
    alpha_pos: float = 0.75
    amp: bool = True
    loss: str = "focal"     # focal | bce | wbce (the last two for ED-MSGNN ablations)
    n_neg: int = 60_000
    prefetch: int = 3
    time_budget_s: float | None = None   # stop after the first epoch that ends past the budget (None = no limit)


def to_device(b: dict, device: str) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


def prefetch(blocks: list[np.ndarray], make_batch: MakeBatch, n_ahead: int) -> Iterator[tuple[np.ndarray, dict]]:
    """Build batches on worker threads while the consumer runs the model (numpy sampling releases the GIL)."""
    with ThreadPoolExecutor(max_workers=max(n_ahead, 1)) as ex:
        futs = []
        it = iter(blocks)
        for _ in range(n_ahead):
            r = next(it, None)
            if r is not None:
                futs.append((r, ex.submit(make_batch, r)))
        while futs:
            rows, f = futs.pop(0)
            r = next(it, None)
            if r is not None:
                futs.append((r, ex.submit(make_batch, r)))
            yield rows, f.result()


@torch.no_grad()
def predict(model: nn.Module, make_batch: MakeBatch, rows: np.ndarray, device: str, batch: int = 512,
            n_ahead: int = 3, amp: bool = False) -> np.ndarray:
    """Logits for ``rows`` (same order)."""
    model.eval()
    out = np.empty(len(rows), np.float32)
    blocks = [np.arange(i, min(i + batch, len(rows))) for i in range(0, len(rows), batch)]
    pos = 0
    for idx, b in prefetch([rows[ix] for ix in blocks], make_batch, n_ahead):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device == "cuda"):
            z = model(to_device(b, device))
        out[pos:pos + len(idx)] = z.float().cpu().numpy()
        pos += len(idx)
    return out


def _loss(cfg: FitConfig, logit: torch.Tensor, y: torch.Tensor, pos_weight: float) -> torch.Tensor:
    if cfg.loss == "focal":
        return focal_loss(logit, y, cfg.gamma, cfg.alpha_pos)
    w = torch.tensor(pos_weight, device=logit.device) if cfg.loss == "wbce" else None
    return nn.functional.binary_cross_entropy_with_logits(logit.float(), y.float(), pos_weight=w)


@dataclass
class FitResult:
    best_val_sub_ap: float
    best_epoch: int
    epochs_run: int
    log: list = field(default_factory=list)
    stopped: str = ""


def fit(model: nn.Module, make_batch: MakeBatch, plan: TrainPlan, val_rows: np.ndarray, y: np.ndarray, *,
        device: str, seed: int, cfg: FitConfig, verbose: bool = True,
        aux_loss: Callable[[torch.Tensor, np.ndarray, torch.Tensor], torch.Tensor] | None = None) -> FitResult:
    """Train with early stopping on ``val_sub_ap``; leaves the best weights loaded in ``model``.

    ``aux_loss(logit, rows, y)`` (optional, training only) is added to the base loss, e.g. ED-MSGNN's ``lambda * L_rank``.
    """
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = cfg.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pos_weight = (cfg.n_neg + len(plan.mates)) / max(len(plan.pos), 1)  # wbce: negatives per positive in the epoch mix
    best, best_state, best_epoch, bad = -1.0, None, -1, 0
    res = FitResult(-1.0, -1, 0)
    t_start = time.time()
    y_val = y[val_rows]
    for epoch in range(cfg.max_epochs):
        t0 = time.time()
        model.train()
        blocks = epoch_batches(plan, epoch, seed, cfg.batch_size, cfg.n_neg)
        tot, n = 0.0, 0
        for rows, b in prefetch(blocks, make_batch, cfg.prefetch):
            yb = torch.from_numpy(y[rows]).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logit = model(to_device(b, device))
            loss = _loss(cfg, logit, yb, pos_weight)
            if aux_loss is not None:
                loss = loss + aux_loss(logit, rows, yb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach()) * len(rows)
            n += len(rows)
        s = predict(model, make_batch, val_rows, device, cfg.eval_batch, cfg.prefetch, use_amp)
        if not np.isfinite(s).all():
            raise FloatingPointError("non-finite validation scores")
        ap = float(average_precision_score(y_val, s))
        row = {"epoch": epoch, "train_loss": tot / max(n, 1), "val_sub_ap": ap, "lr": cfg.lr, "seconds": time.time() - t0}
        res.log.append(row)
        if verbose:
            print(f"   epoch {epoch}: loss {row['train_loss']:.4f}  val_sub_ap {ap:.4f}  ({row['seconds']:.0f}s)", flush=True)
        if ap > best:
            best, best_epoch, bad = ap, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                res.stopped = "early_stopping"
                break
        if cfg.time_budget_s is not None and time.time() - t_start > cfg.time_budget_s:
            res.stopped = "time_budget"
            break
    else:
        res.stopped = "max_epochs"
    model.load_state_dict(best_state)
    res.best_val_sub_ap, res.best_epoch, res.epochs_run = best, best_epoch, len(res.log)
    return res


def write_predictions(run_dir: Path, row_id: np.ndarray, split: np.ndarray, rows_by_split: dict[str, np.ndarray],
                      scores: dict[str, np.ndarray]) -> None:
    """``preds_{val,test}.parquet`` with ``row_id`` and float32 ``score`` covering every row of the split."""
    for name in ("val", "test"):
        assert len(scores[name]) == len(rows_by_split[name])
        pd.DataFrame({"row_id": row_id[rows_by_split[name]].astype(np.int32), "score": scores[name].astype(np.float32)}).to_parquet(
            run_dir / f"preds_{name}.parquet", index=False)
