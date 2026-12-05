"""Language-model cascade on top of a finished ED-MSGNN run.

Stage 2 (ED-MSGNN) picks the top-``N_CAND`` transactions of val and of test. A small open-weights instruction model reads a
text prompt for each candidate and answers Yes / No; the score is ``p_yes / (p_yes + p_no)`` from the next-token logits.
A logistic regression on ``[stage2_logit, llm_score]`` (fitted on the val candidates) re-orders the candidates; every
non-candidate keeps its Stage 2 order below them. The final score is rank-based, so the result is a normal ``preds_*.parquet``.

Layout of this module
  * ``Context`` / ``gather`` / ``render_prompts``: prompts from SANITISED, strictly earlier information only (CPU).
  * ``select_fewshot``: 8 fixed train examples (4 positives, 4 pair-mate negatives).
  * ``structured_features`` / ``fit_lgbm_same_info``: the control that sees exactly the prompt's fields.
  * ``score_ids`` / ``load_model`` / ``score_prompts``: next-token Yes/No scoring (GPU), batched and resumable.
  * ``combine_scores`` / ``final_scores``: the cascade combination and the rank-based score.

Neither ``y`` nor ``injected`` is read by the prompt code. ``y`` is read (separately) to choose the few-shot examples
from train, to fit the control LightGBM on train, and to fit the combiner on the val candidates.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from amlgnn import evaluate as ev
from amlgnn.data import artifacts_dir
from amlgnn.sanitize import FORBIDDEN_EXACT, FORBIDDEN_SUBSTRINGS
from amlgnn.sequences import BIG, AccountEvents, PairEvents, acc_events_path

K_HIST = 8
N_CAND = 3000
N_ICL = 5000
N_SHOT_POS = 4
FEWSHOT_SEED = 20261117
ICL_SEED = 20261118
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

SYSTEM = (
    "You assist a bank's anti-money-laundering analyst. Judge whether a transaction is out of character "
    'for the accounts involved. Answer only "Yes" (suspicious) or "No" (ordinary).'
)
RATIONALE_SYSTEM = (
    "You assist a bank's anti-money-laundering analyst. Judge whether a transaction is out of character "
    "for the accounts involved."
)
QUESTION = "Is this transaction suspicious? Answer Yes or No."
RATIONALE_QUESTION = "Give three short reasons, citing only facts stated above."
RATIONALE_TOKENS = 256  # three reasons need about 150-200 tokens; 100 cut 86-92% of them off


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    system_role: bool  # False: the system text is put in front of the first user turn (Mistral v0.3 template)
    batch_zero: int
    batch_few: int


MODELS: dict[str, ModelSpec] = {
    # used in the thesis: Phi-4-mini (MIT, 3.8B) and OLMo-3-7B-Instruct (Apache-2.0, 7B, open training data); both not gated
    "phi4mini": ModelSpec("phi4mini", "microsoft/Phi-4-mini-instruct", True, 16, 4),
    "olmo3": ModelSpec("olmo3", "allenai/Olmo-3-7B-Instruct", True, 16, 8),
    # alternative models, also supported
    "phi35": ModelSpec("phi35", "microsoft/Phi-3.5-mini-instruct", True, 16, 4),
    "mistral7b": ModelSpec("mistral7b", "mistralai/Mistral-7B-Instruct-v0.3", False, 16, 8),
}
MODES = ("zero_shot", "few_shot")


# =========================================================================== context


@dataclass
class Context:
    """Everything the prompt builder reads. No label column: ``y`` and ``injected`` are not part of it."""

    dataset: str
    ts_min: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    pair_id: np.ndarray
    amount: np.ndarray
    fmt_code: np.ndarray
    fmts: list[str]
    cur_code: np.ndarray
    curs: list[str]
    split: np.ndarray  # object array of "train" / "val" / "test"
    is_merchant: np.ndarray | None  # per account; None = no profile information (counterparty types are not shown)
    acc_text: Callable[[int], str]
    start_dow: int
    acc_ev: AccountEvents
    pair_ev: PairEvents

    @property
    def n(self) -> int:
        return len(self.src)

    @property
    def profile(self) -> bool:
        return self.is_merchant is not None


def no_profile_text(tx: pd.DataFrame, accounts: pd.DataFrame) -> Callable[[int], str]:
    """Account sentences for a dataset without profiles: bank and train-split activity counts only."""
    tr = tx[tx["split"] == "train"]
    n_out = tr.groupby("src").size()
    n_in = tr.groupby("dst").size()
    bank = accounts.set_index("acc")["bank"]
    n_out, n_in = n_out.to_dict(), n_in.to_dict()
    bank = bank.to_dict()

    def text(a: int) -> str:
        return (f"An account at bank {bank.get(a, '?')}. In the training period it sent {n_out.get(a, 0)} payments "
                f"and received {n_in.get(a, 0)} payments.")

    return text


def build_context(tx: pd.DataFrame, accounts: pd.DataFrame, acc_text: Callable[[int], str] | None, start_dow: int,
                  acc_ev: AccountEvents, pair_ev: PairEvents, dataset: str = "transxion", profile: bool = True) -> Context:
    if not np.array_equal(tx["row_id"].to_numpy(), np.arange(len(tx))):
        raise ValueError("tx must be sorted with row_id == position (event indexes store positions)")
    fmt = tx["fmt"].astype("category")
    cur = tx["pay_cur"].astype("category")
    if acc_text is None:
        acc_text = no_profile_text(tx, accounts)
    merch = accounts.sort_values("acc")["is_merchant"].to_numpy(bool) if profile else None
    return Context(
        dataset=dataset, ts_min=tx["ts_min"].to_numpy(np.int64), src=tx["src"].to_numpy(np.int64),
        dst=tx["dst"].to_numpy(np.int64), pair_id=tx["pair_id"].to_numpy(np.int64),
        amount=tx["amount"].to_numpy(np.float64), fmt_code=fmt.cat.codes.to_numpy(np.int16), fmts=[str(c) for c in fmt.cat.categories],
        cur_code=cur.cat.codes.to_numpy(np.int16), curs=[str(c) for c in cur.cat.categories],
        split=tx["split"].astype(str).to_numpy(object), is_merchant=merch, acc_text=acc_text, start_dow=start_dow,
        acc_ev=acc_ev, pair_ev=pair_ev,
    )


def load_context(dataset: str = "transxion", profile: bool = True) -> Context:
    """Context from the artifacts of ``dataset``. ``profile=False`` drops every profile sentence and counterparty type."""
    from amlgnn.data import load_accounts, load_tx

    tx = load_tx(dataset, columns=["row_id", "ts", "ts_min", "src", "dst", "amount", "pay_cur", "fmt", "split", "pair_id"])
    accounts = load_accounts(dataset)
    start_dow = int(tx["ts"].iloc[0].floor("D").day_of_week)
    acc_ev = AccountEvents.load(acc_events_path(dataset, "SANITISED"))
    p = acc_events_path(dataset, "SANITISED")
    pair_ev = PairEvents.load(p.with_name(p.name.replace("acc_events", "pair_events")))
    text_fn = None
    if profile and (artifacts_dir(dataset) / "account_text.parquet").exists():
        t = pd.read_parquet(artifacts_dir(dataset) / "account_text.parquet").sort_values("acc")
        texts = t["text"].tolist()
        text_fn = texts.__getitem__
    elif profile:
        raise FileNotFoundError(f"artifacts/{dataset}/account_text.parquet missing (run amlgnn.text first), or pass profile=False")
    ctx = build_context(tx.drop(columns=["ts"]), accounts, text_fn, start_dow, acc_ev, pair_ev, dataset, profile)
    return ctx


# =========================================================================== history and rendering


@dataclass
class Hist:
    """History of a batch of query rows. Account/pair arrays are ``(B, K)``, oldest first, padded on the left."""

    valid_s: np.ndarray
    gap_s: np.ndarray
    role_s: np.ndarray
    cp_s: np.ndarray
    amt_s: np.ndarray
    fmt_s: np.ndarray
    cur_s: np.ndarray
    valid_d: np.ndarray
    gap_d: np.ndarray
    role_d: np.ndarray
    cp_d: np.ndarray
    amt_d: np.ndarray
    fmt_d: np.ndarray
    cur_d: np.ndarray
    n_pair: np.ndarray
    valid_p: np.ndarray
    gap_p: np.ndarray
    same_p: np.ndarray
    amt_p: np.ndarray
    fmt_p: np.ndarray
    cur_p: np.ndarray


def _account_hist(ctx: Context, acc: np.ndarray, tk: np.ndarray, k: int):
    ev_ = ctx.acc_ev
    pos, _ = ev_.last_k(acc, tk, k)
    valid = pos >= 0
    p = np.where(valid, pos, 0)
    rid = ev_.row_id[p]
    gap = tk[:, None] - ev_.time_key[p]
    return valid, gap, ev_.role[p], ev_.counterparty[p], ctx.amount[rid], ctx.fmt_code[rid], ctx.cur_code[rid]


def gather(ctx: Context, rows: np.ndarray, k: int = K_HIST) -> Hist:
    """Last ``k`` events of the sender, of the receiver and of the pair, strictly before each query row's minute."""
    rows = np.asarray(rows, dtype=np.int64)
    tk = ctx.ts_min[rows]
    s = _account_hist(ctx, ctx.src[rows], tk, k)
    d = _account_hist(ctx, ctx.dst[rows], tk, k)
    pe = ctx.pair_ev
    g = ctx.pair_id[rows]
    pos, _ = pe.last_k(g, tk, k)
    valid = pos >= 0
    p = np.where(valid, pos, 0)
    rid = pe.row_id[p]
    end = np.searchsorted(pe.keys, g * BIG + np.maximum(tk, 0), side="left")
    n_pair = (end - pe.indptr[g]).astype(np.int64)
    q_role = (ctx.src[rows] > ctx.dst[rows]).astype(np.int8)
    return Hist(*s, *d, n_pair, valid, tk[:, None] - pe.time_key[p], pe.role[p] == q_role[:, None],
                ctx.amount[rid], ctx.fmt_code[rid], ctx.cur_code[rid])


def fmt_gap(minutes: float) -> str:
    if minutes < 60:
        return f"{int(minutes)} min"
    if minutes < 48 * 60:
        return f"{minutes / 60:.1f} h"
    return f"{minutes / 1440:.1f} d"


def fmt_amount(x: float) -> str:
    return f"{x:,.2f}"


def _cp_label(ctx: Context, acc: int, sent: bool) -> str:
    if not ctx.profile:
        return "another account"
    return "a merchant" if ctx.is_merchant[acc] else "a person"


def _account_lines(ctx: Context, valid, gap, role, cp, amt, fmt, cur, j: int) -> list[str]:
    lines = []
    for t in range(valid.shape[1] - 1, -1, -1):  # most recent first
        if not valid[j, t]:
            continue
        sent = role[j, t] == 0
        verb, prep = ("sent", "to") if sent else ("received", "from")
        lines.append(f"- {fmt_gap(gap[j, t])} earlier: {verb} {fmt_amount(amt[j, t])} {ctx.curs[cur[j, t]]} by "
                     f"{ctx.fmts[fmt[j, t]]} {prep} {_cp_label(ctx, int(cp[j, t]), sent)}")
    return lines or ["- none"]


def render_prompts(ctx: Context, rows: np.ndarray, h: Hist | None = None) -> list[str]:
    """User-turn text for each row."""
    rows = np.asarray(rows, dtype=np.int64)
    h = h if h is not None else gather(ctx, rows)
    out = []
    for j, r in enumerate(rows):
        tm = int(ctx.ts_min[r])
        wd = WEEKDAYS[(ctx.start_dow + tm // 1440) % 7]
        hour = (tm // 60) % 24
        pair_lines = []
        for t in range(h.valid_p.shape[1] - 1, -1, -1):
            if h.valid_p[j, t]:
                who = "sender to receiver" if h.same_p[j, t] else "receiver to sender"
                pair_lines.append(f"- {fmt_gap(h.gap_p[j, t])} earlier: {who}, {fmt_amount(h.amt_p[j, t])} "
                                  f"{ctx.curs[h.cur_p[j, t]]} by {ctx.fmts[h.fmt_p[j, t]]}")
        n_pair = int(h.n_pair[j])
        pair_head = f"{n_pair}" + (f" (last {len(pair_lines)} shown)" if n_pair > len(pair_lines) else "")
        parts = [
            f"SENDER: {ctx.acc_text(int(ctx.src[r]))}",
            f"RECEIVER: {ctx.acc_text(int(ctx.dst[r]))}",
            f"TRANSACTION: {fmt_amount(ctx.amount[r])} {ctx.curs[ctx.cur_code[r]]} by {ctx.fmts[ctx.fmt_code[r]]} on {wd} at {hour:02d}:00.",
            f"SENDER'S LAST {K_HIST} TRANSACTIONS BEFORE THIS ONE:",
            *_account_lines(ctx, h.valid_s, h.gap_s, h.role_s, h.cp_s, h.amt_s, h.fmt_s, h.cur_s, j),
            f"RECEIVER'S LAST {K_HIST} TRANSACTIONS BEFORE THIS ONE:",
            *_account_lines(ctx, h.valid_d, h.gap_d, h.role_d, h.cp_d, h.amt_d, h.fmt_d, h.cur_d, j),
            f"PRIOR TRANSACTIONS BETWEEN THESE TWO ACCOUNTS: {pair_head}",
            *pair_lines,
            QUESTION,
        ]
        out.append("\n".join(parts))
    return out


# --------------------------------------------------------------------------- prompt safety


_MONEY = re.compile(r"\d[\d,]*\.(\d+)")
_CLOCK_SECONDS = re.compile(r"\b\d{1,2}:\d{2}:\d{2}\b")
_STARTS_WITH = tuple(sorted(set(FORBIDDEN_SUBSTRINGS)))
_WHOLE_WORD = tuple(sorted({n.lower() for n in FORBIDDEN_EXACT} - {"y", "ts"}))


def forbidden_in_prompt(text: str) -> list[str]:
    """Names of forbidden fields found in a prompt (empty list = clean).

    Forbidden substrings are matched at the start of a word (so ``coffee`` does not hit ``fee``) and forbidden column names as
    whole words; also flagged are
    amounts with more than two decimals (raw amounts), clock times with seconds, and the labels ``y`` / ``injected``.
    """
    low = text.lower().replace("secondary", "")  # a school level, not second-level time
    bad = [s for s in _STARTS_WITH if re.search(r"(?<![a-z0-9])" + re.escape(s), low)]
    bad += [s for s in _WHOLE_WORD if re.search(r"(?<![a-z0-9_])" + re.escape(s) + r"(?![a-z0-9_])", low)]
    if any(len(m.group(1)) > 2 for m in _MONEY.finditer(text)):
        bad.append("amount_with_more_than_2_decimals")
    if _CLOCK_SECONDS.search(text):
        bad.append("clock_time_with_seconds")
    if re.search(r"(?<![a-z0-9_])y\s*[=:]\s*[01]\b", low):
        bad.append("label_y")
    return bad


# =========================================================================== few-shot selection


def select_fewshot(ctx: Context, y: np.ndarray, seed: int = FEWSHOT_SEED, n_pos: int = N_SHOT_POS) -> pd.DataFrame:
    """``n_pos`` train positives and, for each, a pair-mate negative (same pair, nearest in time, within 30 days).

    Returns rows ``row_id, answer, shot`` where ``shot`` is the fixed position of the example in the prompt.
    """
    from amlgnn.inputs import PAIR_WINDOW_MIN

    rng = np.random.default_rng(seed)
    train = np.flatnonzero(ctx.split == "train")
    pos = train[y[train] == 1]
    neg_pool = train[y[train] == 0]
    pairs_with_pos = np.unique(ctx.pair_id[pos])
    cand_neg = neg_pool[np.isin(ctx.pair_id[neg_pool], pairs_with_pos)]
    chosen: list[tuple[int, int]] = []
    used_pairs: set[int] = set()
    for p in rng.permutation(pos):
        pid = int(ctx.pair_id[p])
        if pid in used_pairs:
            continue
        mates = cand_neg[ctx.pair_id[cand_neg] == pid]
        mates = mates[np.abs(ctx.ts_min[mates] - ctx.ts_min[p]) <= PAIR_WINDOW_MIN]
        if len(mates) == 0:
            continue
        m = int(mates[np.argmin(np.abs(ctx.ts_min[mates] - ctx.ts_min[p]))])
        chosen.append((int(p), m))
        used_pairs.add(pid)
        if len(chosen) == n_pos:
            break
    if len(chosen) < n_pos:
        raise RuntimeError(f"only {len(chosen)} train positives with a pair-mate negative")
    items = [(p, "Yes") for p, _ in chosen] + [(m, "No") for _, m in chosen]
    order = rng.permutation(len(items))
    return pd.DataFrame({"row_id": [items[i][0] for i in order], "answer": [items[i][1] for i in order],
                         "shot": np.arange(len(items))})


# =========================================================================== candidates


def top_candidates(row_id: np.ndarray, score: np.ndarray, n: int = N_CAND) -> np.ndarray:
    """Row ids of the ``n`` best-scored rows (ties by the evaluation tie key); uses scores only."""
    return np.asarray(row_id)[ev.rank_order(score, row_id)[:n]]


def icl_sample(test_rows: np.ndarray, y: np.ndarray, n: int = N_ICL, seed: int = ICL_SEED) -> np.ndarray:
    """In-context baseline sample: all test positives plus random test negatives up to ``n`` rows.

    This is the one place where ``y`` decides which test rows are scored; the result is reported separately and flagged.
    """
    rng = np.random.default_rng(seed)
    pos = test_rows[y[test_rows] == 1]
    neg = test_rows[y[test_rows] == 0]
    take = rng.choice(neg, size=min(len(neg), max(n - len(pos), 0)), replace=False)
    return np.sort(np.concatenate([pos, take]))


# =========================================================================== chat messages and token ids


def user_texts_to_messages(spec: ModelSpec, user: str, shots: list[tuple[str, str]], system: str = SYSTEM) -> list[dict]:
    """Chat messages: system, ``shots`` (user text, answer) pairs, final user turn."""
    turns: list[dict] = []
    for u, a in shots:
        turns += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    turns.append({"role": "user", "content": user})
    if spec.system_role:
        return [{"role": "system", "content": system}, *turns]
    turns[0] = {"role": "user", "content": f"{system}\n\n{turns[0]['content']}"}
    return turns


def _encode(tok, text: str) -> list[int]:
    add = not (tok.bos_token and text.startswith(tok.bos_token))
    return tok(text, add_special_tokens=add)["input_ids"]


def encode_prompts(tok, spec: ModelSpec, users: list[str], shots: list[tuple[str, str]]) -> tuple[list[int] | None, list[list[int]]]:
    """``(prefix_ids, suffix_ids)``: the few-shot part shared by all prompts, and the rest of each prompt.

    Without shots ``prefix_ids`` is None and the suffixes are whole prompts. With shots the prompt text is split at the start
    of the final user turn; if the template does not allow that split, ``prefix_ids`` is None and suffixes are whole prompts.
    """
    full = [tok.apply_chat_template(user_texts_to_messages(spec, u, shots), tokenize=False, add_generation_prompt=True) for u in users]
    if not shots:
        return None, [_encode(tok, t) for t in full]
    msgs = user_texts_to_messages(spec, users[0], shots)
    prefix = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=False)
    if not all(t.startswith(prefix) for t in full):  # e.g. Phi-3.5 closes a rendered conversation with <|endoftext|>
        for sp in sorted(tok.all_special_tokens, key=len, reverse=True):
            if prefix.endswith(sp) and all(t.startswith(prefix[: -len(sp)]) for t in full):
                prefix = prefix[: -len(sp)]
                break
    if not all(t.startswith(prefix) for t in full):
        return None, [_encode(tok, t) for t in full]
    return _encode(tok, prefix), [tok(t[len(prefix):], add_special_tokens=False)["input_ids"] for t in full]


def answer_token_ids(tok) -> tuple[list[int], list[int]]:
    """Token ids of "Yes" and "No" including leading-space and case variants (first token of each, checked by decoding)."""
    def ids(words: tuple[str, ...], target: str) -> list[int]:
        found = set()
        for w in words:
            for pre in ("", " "):
                t = tok.encode(pre + w, add_special_tokens=False)
                for cand in t[:2]:
                    if tok.decode([cand]).strip().lower() == target:
                        found.add(int(cand))
                        break
        return sorted(found)

    yes, no = ids(("Yes", "yes", "YES"), "yes"), ids(("No", "no", "NO"), "no")
    if not yes or not no:
        raise RuntimeError(f"could not find Yes/No token ids (yes={yes}, no={no})")
    return yes, no


# =========================================================================== scoring


def _last_hidden_to_logits(model, ids, mask, cache):
    """Logits at the last real token of each right-padded row (gathered before the LM head to save memory)."""
    import torch

    use_cache = cache is not None
    base = getattr(model, "model", None)
    head = getattr(model, "lm_head", None)
    n_real = mask.sum(1) if cache is None else mask[:, -ids.shape[1]:].sum(1)
    idx = (n_real - 1).clamp(min=0)
    if base is not None and head is not None:
        h = base(input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=use_cache).last_hidden_state
        h = h[torch.arange(h.shape[0], device=h.device), idx]
        return head(h).float()
    lg = model(input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=use_cache).logits
    return lg[torch.arange(lg.shape[0], device=lg.device), idx].float()


def score_ids(model, prefix_ids: list[int] | None, suffix_ids: list[list[int]], yes: list[int], no: list[int],
              batch_size: int, pad_id: int = 0, device: str | None = None, on_batch: Callable[[np.ndarray, np.ndarray], None] | None = None) -> np.ndarray:
    """Yes/No log-masses for each suffix: ``(n, 2)`` float64 array ``[log p(yes tokens), log p(no tokens)]``.

    Batches are formed from suffixes sorted by length (stable), so the batch composition depends only on the input list. The
    few-shot prefix is run once and its key/value cache is expanded to each batch (``prefix_ids``); suffixes are right-padded.
    A batch that runs out of memory is retried at half the size.
    """
    import torch

    device = device or next(model.parameters()).device
    order = np.argsort([len(s) for s in suffix_ids], kind="stable")
    out = np.zeros((len(suffix_ids), 2), dtype=np.float64)
    yes_t = torch.tensor(yes, device=device)
    no_t = torch.tensor(no, device=device)
    pcache = None
    n_pre = 0
    with torch.inference_mode():
        if prefix_ids:
            p = torch.tensor([prefix_ids], device=device)
            o = model(input_ids=p, attention_mask=torch.ones_like(p), use_cache=True)
            pcache, n_pre = o.past_key_values, len(prefix_ids)

        def run(sel: np.ndarray) -> np.ndarray:
            seqs = [suffix_ids[i] for i in sel]
            L = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
            m = torch.zeros((len(seqs), L), dtype=torch.long)
            for r, s in enumerate(seqs):
                ids[r, : len(s)] = torch.tensor(s)
                m[r, : len(s)] = 1
            ids, m = ids.to(device), m.to(device)
            cache = None
            if pcache is not None:
                cache = copy.deepcopy(pcache)
                cache.batch_repeat_interleave(len(seqs))
                m = torch.cat([torch.ones((len(seqs), n_pre), dtype=m.dtype, device=device), m], dim=1)
            lg = _last_hidden_to_logits(model, ids, m, cache)
            lp = torch.log_softmax(lg.double(), dim=-1)
            return torch.stack([torch.logsumexp(lp[:, yes_t], 1), torch.logsumexp(lp[:, no_t], 1)], 1).cpu().numpy()

        i = 0
        bs = batch_size
        while i < len(order):
            sel = order[i: i + bs]
            try:
                res = run(sel)
            except torch.cuda.OutOfMemoryError:
                if bs == 1:
                    raise
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                print(f"OOM: batch size now {bs}", flush=True)
                continue
            out[sel] = res
            if on_batch is not None:
                on_batch(sel, res)
            i += len(sel)
    return out


def llm_score_from_logmass(lm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``score = p_yes / (p_yes + p_no)`` and the log-odds ``log p_yes - log p_no`` (float64)."""
    logit = lm[:, 0] - lm[:, 1]
    return 1.0 / (1.0 + np.exp(-logit)), logit


# --------------------------------------------------------------------------- model loading and the run loop


def model_info(spec: ModelSpec) -> dict:
    """Licence and commit hash of the model repository at download time (from the hub API)."""
    from huggingface_hub import model_info as hf_info

    info = hf_info(spec.hf_id)
    card = getattr(info, "card_data", None)
    return {"hf_id": spec.hf_id, "revision": info.sha, "license": getattr(card, "license", None) if card else None,
            "gated": getattr(info, "gated", None)}


def compute_dtype():
    """bfloat16 where the GPU supports it (L4, A100); float16 otherwise (T4, P100 have no native bfloat16)."""
    import torch

    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def load_model(spec: ModelSpec, revision: str | None = None, quant4: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    kw: dict = {"revision": revision, "device_map": "cuda" if torch.cuda.is_available() else None}
    if quant4:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    else:
        dt = compute_dtype()
        try:
            model = AutoModelForCausalLM.from_pretrained(spec.hf_id, dtype=dt, **kw)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(spec.hf_id, torch_dtype=dt, **kw)
        return tok, model.eval()
    return tok, AutoModelForCausalLM.from_pretrained(spec.hf_id, **kw).eval()


def score_prompts(tok, model, spec: ModelSpec, prompts: pd.DataFrame, fewshot: list[tuple[str, str]], cache_path: Path,
                  limit: int | None = None, flush_every: int = 20, use_prefix: bool = True, batch_size: int | None = None) -> pd.DataFrame:
    """Score ``prompts`` (``row_id``, ``user``) and keep the scores in ``cache_path`` (parquet) every ``flush_every`` batches.

    Rows already in ``cache_path`` are not scored again, so an interrupted run continues where it stopped.
    """
    cols = ["row_id", "llm_score", "llm_logit", "log_yes", "log_no"]
    done = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame({"row_id": np.empty(0, np.int64), **{c: np.empty(0) for c in cols[1:]}})
    todo = prompts[~prompts["row_id"].isin(done["row_id"])]
    if limit is not None:
        todo = todo.head(limit)
    if todo.empty:
        return done
    yes, no = answer_token_ids(tok)
    prefix, suffixes = encode_prompts(tok, spec, todo["user"].tolist(), fewshot)
    if prefix is not None and not use_prefix:
        suffixes = [prefix + s for s in suffixes]
        prefix = None
    bs = batch_size or (spec.batch_few if fewshot else spec.batch_zero)
    rid = todo["row_id"].to_numpy()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    partial = np.full((len(suffixes), 2), np.nan)
    counter = {"n": 0}

    def table(mask: np.ndarray) -> pd.DataFrame:
        sc, lo = llm_score_from_logmass(partial[mask])
        return pd.DataFrame({"row_id": rid[mask], "llm_score": sc, "llm_logit": lo, "log_yes": partial[mask, 0], "log_no": partial[mask, 1]})

    def on_batch(sel: np.ndarray, res: np.ndarray) -> None:
        partial[sel] = res
        counter["n"] += 1
        if counter["n"] % flush_every == 0:
            merged = pd.concat([done, table(~np.isnan(partial[:, 0]))], ignore_index=True)
            merged.to_parquet(cache_path, index=False)
            print(f"  {len(merged)} scored ({spec.key}, {'few' if fewshot else 'zero'}-shot)", flush=True)

    score_ids(model, prefix, suffixes, yes, no, bs, tok.pad_token_id, on_batch=on_batch)
    merged = pd.concat([done, table(~np.isnan(partial[:, 0]))], ignore_index=True)
    merged.to_parquet(cache_path, index=False)
    return merged


def generate_rationales(tok, model, spec: ModelSpec, users: list[str], max_new_tokens: int = RATIONALE_TOKENS, batch_size: int = 8,
                        truncated: list[bool] | None = None) -> list[str]:
    """Greedy rationales for the zero-shot prompt with the question replaced by the reasons instruction.

    ``truncated``, if given, receives one flag per rationale: True when generation stopped at ``max_new_tokens``
    without an end-of-sequence token."""
    import torch

    tok.padding_side = "left"
    outs: list[str] = []
    for a in range(0, len(users), batch_size):
        texts = []
        for u in users[a: a + batch_size]:
            u2 = u[: -len(QUESTION)] + RATIONALE_QUESTION if u.endswith(QUESTION) else u + "\n" + RATIONALE_QUESTION
            texts.append(tok.apply_chat_template(user_texts_to_messages(spec, u2, [], RATIONALE_SYSTEM), tokenize=False, add_generation_prompt=True))
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=not (tok.bos_token and texts[0].startswith(tok.bos_token))).to(model.device)
        with torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        new = g[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
        if truncated is not None:
            gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
            stop = {i for i in (tok.eos_token_id, tok.pad_token_id) if i is not None}
            stop |= set(gen_eos) if isinstance(gen_eos, list) else ({gen_eos} if gen_eos is not None else set())
            truncated += [bool(new.shape[1] >= max_new_tokens and int(row[-1]) not in stop) for row in new]
    tok.padding_side = "right"
    return [o.strip() for o in outs]


# =========================================================================== combination


def final_scores(row_id: np.ndarray, stage2: np.ndarray, cand_id: np.ndarray, cand_score: np.ndarray) -> np.ndarray:
    """Rank-based final score ``1 - rank / n``: candidates by ``cand_score`` first, every other row by Stage 2 below them."""
    row_id = np.asarray(row_id)
    is_cand = np.isin(row_id, cand_id)
    key = np.asarray(stage2, dtype=np.float64).copy()
    cs = pd.Series(np.asarray(cand_score, dtype=np.float64), index=np.asarray(cand_id))
    key[is_cand] = cs.reindex(row_id[is_cand]).to_numpy()
    if np.isnan(key).any():
        raise ValueError("a candidate has no score")
    order = np.lexsort((ev._tie_key(row_id), -key, ~is_cand))
    rank = np.empty(len(row_id), dtype=np.float64)
    rank[order] = np.arange(len(row_id))
    return 1.0 - rank / len(row_id)


@dataclass
class Combiner:
    """Logistic regression on standardised ``[stage2_logit, llm_score]``, fitted on the val candidates."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def decision(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float64) - self.mean) / self.scale) @ self.coef + self.intercept


def fit_combiner(X: np.ndarray, y: np.ndarray, seed: int = 0) -> Combiner:
    from sklearn.linear_model import LogisticRegression

    X = np.asarray(X, dtype=np.float64)
    mean, scale = X.mean(0), X.std(0)
    scale = np.where(scale > 0, scale, 1.0)
    lr = LogisticRegression(C=1.0, max_iter=2000, random_state=seed).fit((X - mean) / scale, y)
    return Combiner(mean, scale, lr.coef_[0], float(lr.intercept_[0]))


# =========================================================================== structured control (LightGBM)


def account_struct(accounts: pd.DataFrame, tx_for_stats: pd.DataFrame) -> pd.DataFrame:
    """Per-account structured fields behind the account sentence (profile and train-split behaviour, rounded as in the text)."""
    from amlgnn import text as txt

    acc = accounts.sort_values("acc").reset_index(drop=True)
    st = txt.account_stats(tx_for_stats, acc)
    out = pd.DataFrame(index=acc["acc"].to_numpy())
    out["is_merchant"] = acc["is_merchant"].to_numpy(float)
    for c in ("education", "gender", "marital", "occupation", "m_type", "m_industry", "m_status"):
        if c in acc.columns:
            out[c] = pd.Categorical(acc[c]).codes.astype(float)
    for c in ("age", "m_capital"):
        if c in acc.columns:
            out[c] = acc[c].to_numpy(float)
    if "m_est_date" in acc.columns:
        out["m_est_year"] = pd.to_datetime(acc["m_est_date"]).dt.year.to_numpy(float)
    has = (st["out_count"] + st["in_count"]).to_numpy() > 0
    for c, f in (("per_month_out", lambda s: s.map(txt._count)), ("per_month_in", lambda s: s.map(txt._count))):
        out[c] = np.where(has, f(st[c]).to_numpy(float), np.nan)
    out["out_median"] = st["out_median"].round().to_numpy(float)
    out["in_median"] = st["in_median"].round().to_numpy(float)
    out["share_merchant"] = (100 * st["share_merchant"]).round().to_numpy(float)
    out["n_payers"] = st["n_payers"].to_numpy(float)
    out["top_fmt"] = pd.Categorical(st["top_fmt"]).codes.astype(float)
    out["top_hour_band"] = pd.Series(st["top_hour_band"]).astype(str).str.slice(8, 10).replace("", np.nan).astype(float).to_numpy()
    return out


def structured_features(ctx: Context, rows: np.ndarray, acc_feats: pd.DataFrame | None, h: Hist | None = None) -> pd.DataFrame:
    """One row of numbers per query row with exactly the fields that appear in the prompt (no more)."""
    rows = np.asarray(rows, dtype=np.int64)
    h = h if h is not None else gather(ctx, rows)
    tm = ctx.ts_min[rows]
    cols: dict[str, np.ndarray] = {
        "amount": ctx.amount[rows], "fmt": ctx.fmt_code[rows].astype(float), "cur": ctx.cur_code[rows].astype(float),
        "weekday": ((ctx.start_dow + tm // 1440) % 7).astype(float), "hour": ((tm // 60) % 24).astype(float),
        "n_pair": h.n_pair.astype(float),
    }
    for side, (valid, gap, role, cp, amt, fmt, cur) in (
        ("s", (h.valid_s, h.gap_s, h.role_s, h.cp_s, h.amt_s, h.fmt_s, h.cur_s)),
        ("d", (h.valid_d, h.gap_d, h.role_d, h.cp_d, h.amt_d, h.fmt_d, h.cur_d)),
    ):
        for t in range(valid.shape[1]):
            v = valid[:, t]
            cols[f"{side}{t}_gap"] = np.where(v, gap[:, t], np.nan)
            cols[f"{side}{t}_sent"] = np.where(v, (role[:, t] == 0).astype(float), np.nan)
            cols[f"{side}{t}_amt"] = np.where(v, amt[:, t], np.nan)
            cols[f"{side}{t}_fmt"] = np.where(v, fmt[:, t].astype(float), np.nan)
            cols[f"{side}{t}_cur"] = np.where(v, cur[:, t].astype(float), np.nan)
            if ctx.profile:
                cols[f"{side}{t}_cp_merchant"] = np.where(v, ctx.is_merchant[cp[:, t]].astype(float), np.nan)
    for t in range(h.valid_p.shape[1]):
        v = h.valid_p[:, t]
        cols[f"p{t}_gap"] = np.where(v, h.gap_p[:, t], np.nan)
        cols[f"p{t}_same"] = np.where(v, h.same_p[:, t].astype(float), np.nan)
        cols[f"p{t}_amt"] = np.where(v, h.amt_p[:, t], np.nan)
        cols[f"p{t}_fmt"] = np.where(v, h.fmt_p[:, t].astype(float), np.nan)
        cols[f"p{t}_cur"] = np.where(v, h.cur_p[:, t].astype(float), np.nan)
    df = pd.DataFrame(cols)
    if acc_feats is not None:
        for side, a in (("s", ctx.src[rows]), ("d", ctx.dst[rows])):
            f = acc_feats.reindex(a).reset_index(drop=True)
            f.columns = [f"{side}_{c}" for c in f.columns]
            df = pd.concat([df, f], axis=1)
    return df


def fit_lgbm_same_info(ctx: Context, acc_feats: pd.DataFrame | None, y: np.ndarray, seed: int = 0,
                       n_random_neg: int = 200_000, n_mate_cap: int = 100_000, n_estimators: int = 400):
    """LightGBM on train rows with the prompt's structured fields; all positives, pair-mate negatives and random negatives."""
    import lightgbm as lgb
    from amlgnn.inputs import pair_mates

    rng = np.random.default_rng(seed)
    train = np.flatnonzero(ctx.split == "train")
    pos = train[y[train] == 1]
    mates = pair_mates(ctx.pair_id, ctx.ts_min, y, train)
    if len(mates) > n_mate_cap:
        mates = rng.choice(mates, n_mate_cap, replace=False)
    neg = train[y[train] == 0]
    rand = rng.choice(neg, min(n_random_neg, len(neg)), replace=False)
    rows = np.unique(np.concatenate([pos, mates, rand]))
    X = structured_features(ctx, rows, acc_feats)
    model = lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, min_child_samples=50, random_state=seed, deterministic=True,
                               force_row_wise=True, verbose=-1)
    model.fit(X, y[rows])
    return model, list(X.columns)


# =========================================================================== bookkeeping


def prompt_table(ctx: Context, y: np.ndarray, cand: dict[str, np.ndarray], icl_rows: np.ndarray, shots: pd.DataFrame) -> pd.DataFrame:
    """The one table the GPU machine needs: a unique row per prompt, flags for the sets it belongs to, and the few-shot answers."""
    del y  # labels are not part of the table; the few-shot answers come from ``shots``
    rows = np.unique(np.concatenate([cand["val"], cand["test"], icl_rows, shots["row_id"].to_numpy()]))
    users = []
    for a in range(0, len(rows), 20_000):
        users += render_prompts(ctx, rows[a: a + 20_000])
    df = pd.DataFrame({"row_id": rows.astype(np.int64), "user": users})
    df["val_cand"] = df["row_id"].isin(cand["val"])
    df["test_cand"] = df["row_id"].isin(cand["test"])
    df["icl"] = df["row_id"].isin(icl_rows)
    sh = shots.set_index("row_id")
    df["fewshot"] = df["row_id"].isin(sh.index)
    df["shot"] = df["row_id"].map(sh["shot"]).fillna(-1).astype(int)
    df["answer"] = df["row_id"].map(sh["answer"]).fillna("")
    df["system"] = SYSTEM
    return df


def fewshot_pairs(prompts: pd.DataFrame) -> list[tuple[str, str]]:
    f = prompts[prompts["fewshot"]].sort_values("shot")
    return list(zip(f["user"], f["answer"]))


def json_dump(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def cascade_scores(cand: pd.DataFrame, llm_score: pd.Series) -> tuple[Combiner, dict[str, np.ndarray]]:
    """Combined score on the candidates of each split.

    ``cand``: ``row_id, split ("val"/"test"), stage2, y`` (``y`` only used on val). ``llm_score`` is indexed by ``row_id``.
    Returns the combiner fitted on the val candidates and ``{"val": ..., "test": ...}`` decision values aligned with the
    rows of ``cand`` of that split (in the order they appear there).
    """
    v = cand[cand["split"] == "val"]
    Xv = np.c_[v["stage2"].to_numpy(), llm_score.reindex(v["row_id"]).to_numpy()]
    comb = fit_combiner(Xv, v["y"].to_numpy().astype(int))
    out = {"val": comb.decision(Xv)}
    t = cand[cand["split"] == "test"]
    out["test"] = comb.decision(np.c_[t["stage2"].to_numpy(), llm_score.reindex(t["row_id"]).to_numpy()])
    return comb, out
