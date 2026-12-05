"""Language-model cascade: prompt contents and causality, few-shot selection, cascade combination, Yes/No scoring (tiny model)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amlgnn.models import llm
from amlgnn.sequences import AccountEvents, PairEvents

N_ACC = 40
FMTS = ["Card", "Cash", "Mobile", "Transfer"]


def synth_tx(n: int = 4000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    ts_min = np.sort(rng.integers(0, 60 * 24 * 30, n))  # many rows share a minute
    src = rng.integers(0, N_ACC, n)
    dst = (src + rng.integers(1, N_ACC, n)) % N_ACC
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    pair = pd.factorize(lo * 1000 + hi)[0]
    split = np.where(np.arange(n) < 0.6 * n, "train", np.where(np.arange(n) < 0.8 * n, "val", "test"))
    y = np.zeros(n, int)
    pos = rng.choice(np.flatnonzero(split == "train"), 60, replace=False)
    y[pos] = 1
    # make every positive have a pair-mate negative close in time
    for p in pos[:30]:
        q = p + 1 if p + 1 < n and y[p + 1] == 0 else p - 1
        src[q], dst[q], pair[q], ts_min[q] = src[p], dst[p], pair[p], ts_min[p]
    tx = pd.DataFrame({
        "row_id": np.arange(n), "ts_min": ts_min, "src": src, "dst": dst, "pair_id": pair,
        "amount": np.round(rng.lognormal(4, 1, n), 2), "pay_cur": pd.Categorical(rng.choice(["CNY", "USD"], n)),
        "fmt": pd.Categorical(rng.choice(FMTS, n)), "split": split,
    })
    acc = pd.DataFrame({"acc": np.arange(N_ACC), "is_merchant": np.arange(N_ACC) % 5 == 0, "bank": 1})
    return tx, acc, y


@pytest.fixture(scope="module")
def world():
    tx, acc, y = synth_tx()
    ctx = llm.build_context(tx, acc, lambda a: f"Account number {a} is a test account.", start_dow=2,
                            acc_ev=AccountEvents.build(tx, "SANITISED", N_ACC), pair_ev=PairEvents.build(tx, "SANITISED"))
    return tx, acc, y, ctx


def test_context_has_no_label_fields(world):
    _, _, _, ctx = world
    names = set(vars(ctx))
    assert not {"y", "injected", "label", "comp_id"} & names


def test_history_is_strictly_earlier_and_matches_brute_force(world):
    tx, _, _, ctx = world
    rows = np.random.default_rng(1).choice(len(tx), 300, replace=False)
    h = llm.gather(ctx, rows)
    for j, r in enumerate(rows):
        q = tx.iloc[r]
        mine = np.flatnonzero(h.valid_s[j])
        # strictly earlier minute for every event shown, so same-minute rows are invisible
        assert (h.gap_s[j, mine] >= 1).all() and (h.gap_d[j, np.flatnonzero(h.valid_d[j])] >= 1).all()
        assert (h.gap_p[j, np.flatnonzero(h.valid_p[j])] >= 1).all()
        past = tx[(tx["ts_min"] < q["ts_min"]) & ((tx["src"] == q["src"]) | (tx["dst"] == q["src"]))]
        exp = past.sort_values(["ts_min", "row_id"]).tail(llm.K_HIST)
        assert len(mine) == len(exp)
        assert sorted(h.gap_s[j, mine].tolist()) == sorted((q["ts_min"] - exp["ts_min"]).tolist())
        past_pair = tx[(tx["ts_min"] < q["ts_min"]) & (tx["pair_id"] == q["pair_id"])]
        assert h.n_pair[j] == len(past_pair)


def test_prompts_are_clean_and_follow_the_template(world):
    _, _, _, ctx = world
    rows = np.arange(0, 4000, 37)
    prompts = llm.render_prompts(ctx, rows)
    for p in prompts:
        assert llm.forbidden_in_prompt(p) == []
        assert p.startswith("SENDER: ") and p.rstrip().endswith(llm.QUESTION)
        for tag in ("RECEIVER: ", "TRANSACTION: ", "SENDER'S LAST 8 TRANSACTIONS BEFORE THIS ONE:",
                    "RECEIVER'S LAST 8 TRANSACTIONS BEFORE THIS ONE:", "PRIOR TRANSACTIONS BETWEEN THESE TWO ACCOUNTS:"):
            assert tag in p


def test_forbidden_detector_catches_planted_fields():
    base = "SENDER: x\nTRANSACTION: 10.50 CNY by Card on Monday at 14:00.\n"
    assert llm.forbidden_in_prompt(base) == []
    assert llm.forbidden_in_prompt("a coffee merchant, secondary school") == []  # words that merely contain a field name
    for bad in ("the fee ratio is low", "zero_fee flag", "injected = true", "amount_raw 12.345", "10.123 CNY", "at 14:03:22",
                "y=1", "second-level time", "decimals"):
        assert llm.forbidden_in_prompt(bad), bad
    assert llm.forbidden_in_prompt("age 3 years old") == []  # the letter y alone is not a label


def test_weekday_and_hour(world):
    tx, _, _, ctx = world
    r = 100
    p = llm.render_prompts(ctx, np.array([r]))[0]
    tm = int(tx["ts_min"][r])
    assert f"on {llm.WEEKDAYS[(2 + tm // 1440) % 7]} at {(tm // 60) % 24:02d}:00" in p


def test_no_profile_prompts_hide_counterparty_types():
    tx, acc, _ = synth_tx()
    ctx = llm.build_context(tx, acc, None, 0, AccountEvents.build(tx, "SANITISED", N_ACC), PairEvents.build(tx, "SANITISED"), profile=False)
    p = "\n".join(llm.render_prompts(ctx, np.arange(1000, 1040)))
    assert "merchant" not in p and "person" not in p and "another account" in p
    assert "An account at bank 1." in p


def test_fewshot_selection(world):
    tx, _, y, ctx = world
    s = llm.select_fewshot(ctx, y)
    assert len(s) == 8 and s["answer"].tolist().count("Yes") == 4 and s["answer"].tolist().count("No") == 4
    assert (ctx.split[s["row_id"].to_numpy()] == "train").all()
    yy = y[s["row_id"].to_numpy()]
    assert (yy == (s["answer"] == "Yes").to_numpy()).all()
    pairs = ctx.pair_id[s["row_id"].to_numpy()]
    assert len(set(pairs)) == 4  # each negative shares the pair of one positive
    assert s.equals(llm.select_fewshot(ctx, y))  # fixed


def test_candidates_and_icl_sample(world):
    tx, _, y, ctx = world
    rng = np.random.default_rng(0)
    score = rng.normal(size=len(tx))
    test = np.flatnonzero(ctx.split == "test")
    c = llm.top_candidates(test, score[test], 50)
    assert set(c) == set(test[np.argsort(-score[test])[:50]])
    s = llm.icl_sample(test, y, 300)
    assert len(s) == 300 and set(test[y[test] == 1]) <= set(s) and set(s) <= set(test)


def test_final_scores_keep_candidates_above_the_rest():
    rng = np.random.default_rng(0)
    n = 1000
    rid = np.arange(n) + 5000
    s2 = rng.normal(size=n)
    cand = rid[np.argsort(-s2)[:100]]
    new = rng.normal(size=100)
    f = llm.final_scores(rid, s2, cand, new)
    is_c = np.isin(rid, cand)
    assert f[is_c].min() > f[~is_c].max()
    assert len(np.unique(f)) == n and f.max() <= 1.0 and f.min() > 0
    # inside the candidates the order is the new score, outside it is Stage 2
    assert np.array_equal(np.argsort(-f[is_c]), np.argsort(-new[np.argsort(np.argsort(cand))][np.argsort(rid[is_c])]) if False else np.argsort(-pd.Series(new, index=cand).reindex(rid[is_c]).to_numpy()))
    assert np.array_equal(np.argsort(-f[~is_c]), np.argsort(-s2[~is_c]))


def test_combiner_uses_both_inputs():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    X = np.c_[y + rng.normal(0, 1, 2000), y + rng.normal(0, 1, 2000)]
    c = llm.fit_combiner(X, y)
    assert (c.coef > 0).all()
    cand = pd.DataFrame({"row_id": np.arange(4000), "split": ["val"] * 2000 + ["test"] * 2000, "stage2": np.r_[X[:, 0], X[:, 0]],
                         "y": np.r_[y, np.zeros(2000)]})
    comb, out = llm.cascade_scores(cand, pd.Series(np.r_[X[:, 1], X[:, 1]], index=np.arange(4000)))
    assert np.allclose(out["val"], out["test"]) and np.allclose(out["val"], c.decision(X))


def test_llm_score_formula():
    lm = np.log(np.array([[0.3, 0.1], [0.01, 0.5]]))
    sc, lo = llm.llm_score_from_logmass(lm)
    assert np.allclose(sc, [0.75, 0.01 / 0.51]) and np.allclose(lo, np.log([3.0, 0.02]))


def test_structured_features_match_prompt_fields(world):
    _, _, _, ctx = world
    rows = np.arange(100, 140)
    X = llm.structured_features(ctx, rows, None)
    assert not any(c in X.columns for c in ("y", "injected"))
    assert (X["n_pair"] >= 0).all() and X["s0_gap"].dropna().ge(1).all()


# --------------------------------------------------------------------------- scoring with a tiny model


class FakeTok:
    """Character-level tokenizer with just enough of the chat-template interface."""

    bos_token = "<s>"
    pad_token_id = 0
    pad_token = "<pad>"
    eos_token = "</s>"

    def __init__(self) -> None:
        self.vocab = {"<pad>": 0, "<s>": 1}
        for w in ("Yes", "No", "yes", "no", " Yes", " No"):
            self.vocab[w] = len(self.vocab)
        self.inv = {}

    def _ids(self, text: str) -> list[int]:
        out = []
        for ch in text:
            out.append(10 + (ord(ch) % 50))
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.vocab[text]] if text in self.vocab else self._ids(text)

    def decode(self, ids) -> str:
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv.get(i, "?") for i in ids)

    def __call__(self, text: str, add_special_tokens: bool = True):
        return {"input_ids": ([1] if add_special_tokens else []) + self._ids(text)}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        s = "<s>"
        for m in msgs:
            s += f"[{m['role'][0]}]{m['content']}</s>"
        return s + ("[a]" if add_generation_prompt else "")


def _tiny(kind: str):
    torch = pytest.importorskip("torch")
    import transformers as T

    torch.manual_seed(0)
    kw = dict(vocab_size=80, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=2048)
    cls = {"llama": (T.LlamaConfig, T.LlamaForCausalLM), "mistral": (T.MistralConfig, T.MistralForCausalLM),
           "phi3": (T.Phi3Config, T.Phi3ForCausalLM)}[kind]
    if kind == "phi3":
        kw.update(num_key_value_heads=4, pad_token_id=0)
    return cls[1](cls[0](**kw)).eval().float()


@pytest.fixture(scope="module", params=["llama", "mistral", "phi3"])
def tiny_model(request):
    return _tiny(request.param)


SPEC = llm.ModelSpec("fake", "none", True, 4, 3)


def _prompts(n: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({"row_id": np.arange(n) + 100, "user": ["x" * int(k) + " ok?" for k in rng.integers(3, 40, n)]})


SHOTS = [("shot one", "Yes"), ("shot two!", "No")]


def test_answer_token_ids_handles_variants():
    tok = FakeTok()
    yes, no = llm.answer_token_ids(tok)
    assert len(yes) >= 2 and len(no) >= 2 and not set(yes) & set(no)


def test_prefix_cache_equals_whole_prompt_scoring(tiny_model):
    tok = FakeTok()
    yes, no = llm.answer_token_ids(tok)
    users = _prompts()["user"].tolist()
    prefix, suf = llm.encode_prompts(tok, SPEC, users, SHOTS)
    assert prefix is not None
    a = llm.score_ids(tiny_model, prefix, suf, yes, no, 4, device="cpu")
    b = llm.score_ids(tiny_model, None, [prefix + s for s in suf], yes, no, 3, device="cpu")
    assert np.allclose(a, b, atol=1e-4)


def test_scores_do_not_depend_on_batch_size(tiny_model):
    tok = FakeTok()
    yes, no = llm.answer_token_ids(tok)
    prefix, suf = llm.encode_prompts(tok, SPEC, _prompts()["user"].tolist(), [])
    a = llm.score_ids(tiny_model, prefix, suf, yes, no, 1, device="cpu")
    b = llm.score_ids(tiny_model, prefix, suf, yes, no, 8, device="cpu")
    assert np.allclose(a, b, atol=1e-4)
    # determinism: the same call twice gives identical numbers
    assert np.array_equal(b, llm.score_ids(tiny_model, prefix, suf, yes, no, 8, device="cpu"))


def test_score_prompts_is_resumable(tiny_model, tmp_path):
    tok = FakeTok()
    pr = _prompts()
    path = tmp_path / "s.parquet"
    first = llm.score_prompts(tok, tiny_model, SPEC, pr, SHOTS, path, limit=5, flush_every=1)
    assert len(first) == 5
    full = llm.score_prompts(tok, tiny_model, SPEC, pr, SHOTS, path, flush_every=1)
    assert len(full) == 11 and full["row_id"].is_unique
    once = llm.score_prompts(tok, tiny_model, SPEC, pr, SHOTS, tmp_path / "t.parquet")
    m = full.merge(once, on="row_id", suffixes=("_a", "_b"))
    assert np.allclose(m["llm_logit_a"], m["llm_logit_b"], atol=1e-4)
    # nothing left to do: the cache is returned untouched
    assert len(llm.score_prompts(tok, tiny_model, SPEC, pr, SHOTS, path)) == 11


def test_system_text_merged_into_first_user_turn_without_system_role():
    spec = llm.ModelSpec("m", "m", False, 1, 1)
    msgs = llm.user_texts_to_messages(spec, "final", [("a", "Yes")])
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"] and msgs[0]["content"].startswith(llm.SYSTEM)
    msgs = llm.user_texts_to_messages(llm.MODELS["phi35"], "final", [])
    assert [m["role"] for m in msgs] == ["system", "user"]


# --------------------------------------------------------------------------- real tokenizers (skipped when not cached)


@pytest.mark.parametrize("key", ["phi4mini", "olmo3", "phi35", "mistral7b"])
def test_real_tokenizer_prefix_split_and_rationales(key):
    torch = pytest.importorskip("torch")
    import transformers as T

    spec = llm.MODELS[key]
    try:
        tok = T.AutoTokenizer.from_pretrained(spec.hf_id, local_files_only=True)
    except Exception:
        pytest.skip("tokenizer not cached")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    users = [f"TRANSACTION: {10 + i}.00 CNY by Card on Monday at 10:00.\n{llm.QUESTION}" for i in range(5)]
    prefix, suf = llm.encode_prompts(tok, spec, users, SHOTS)
    assert prefix is not None
    full = tok.apply_chat_template(llm.user_texts_to_messages(spec, users[0], SHOTS), tokenize=False, add_generation_prompt=True)
    assert prefix + suf[0] == llm._encode(tok, full)
    yes, no = llm.answer_token_ids(tok)
    assert yes and no and not set(yes) & set(no)
    torch.manual_seed(0)
    V = len(tok)
    cfg = T.LlamaConfig(vocab_size=V, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                        max_position_embeddings=4096)
    model = T.LlamaForCausalLM(cfg).eval().float()
    a = llm.score_ids(model, prefix, suf, yes, no, 2, tok.pad_token_id, device="cpu")
    b = llm.score_ids(model, None, [prefix + s for s in suf], yes, no, 5, tok.pad_token_id, device="cpu")
    assert np.allclose(a, b, atol=1e-3)
    trunc: list[bool] = []
    outs = llm.generate_rationales(tok, model, spec, users[:3], max_new_tokens=5, batch_size=2, truncated=trunc)
    assert len(outs) == 3 and len(trunc) == 3
