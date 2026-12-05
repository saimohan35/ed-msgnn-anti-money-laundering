"""Ablation table: every ED-MSGNN variant against the headline ``edmsgnn`` on the same seeds.

For each run: mean over its seeds of overall AP, person-sender AP, recall@0.5%, Stage A AP, Stage B AUC and case-level
recall@0.5% by typology; and the seed-paired difference to ``edmsgnn`` (seeds both have, normally 0-2) with the number of
seeds on which the variant is higher. ``where`` says in which stage a difference shows: a stage counts when the paired
mean difference is at least ``MIN_DIFF`` and has the same sign on every shared seed (with 3 seeds this is a coarse
screen, not a significance test).

    uv run python scripts/wp9_ablation_table.py      # -> results/tables/wp9_ablations.{csv,md,tex}
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from amlgnn import evaluate as ev

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "results" / "runs"
OUT = REPO / "results" / "tables"
BASE = "edmsgnn"
MIN_DIFF = {"ap": 0.01, "stage_a_ap": 0.02, "stage_b_auc": 0.01}
RUN_RE = re.compile(r"wp9_(?P<model>.+)_(?P<view>sanitised|raw)_default_s(?P<seed>\d+)$")


def load() -> pd.DataFrame:
    rows = []
    for d in sorted(RUNS.glob("wp9_*")):
        m = RUN_RE.match(d.name)
        if not m or not (d / "metrics.json").exists():
            continue
        x = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        r = {"model": m["model"], "view": m["view"].upper(), "seed": int(m["seed"]), "ap": x["ap"],
             "person_ap": x["person_sender"]["ap"], "recall@0.5%": x["recall@0.5%"], "stage_a_ap": x["stage_a"]["ap"],
             "stage_b_auc": x["stage_b"]["auc"], "case_recall@0.5%": x["case_level"]["recall@0.5%"]}
        for ty, v in x["case_level"].get("by_typology", {}).items():
            r[f"ty_{ty}"] = v["recall@0.5%"]
        rows.append(r)
    return pd.DataFrame(rows)


def table(df: pd.DataFrame) -> pd.DataFrame:
    base = df[(df["model"] == BASE) & (df["view"] == "SANITISED")].set_index("seed")
    ty_cols = sorted(c for c in df.columns if c.startswith("ty_"))
    rows = []
    for (model, view), g in df.groupby(["model", "view"], sort=False):
        g = g.set_index("seed")
        r = {"model": model, "view": view, "n_seeds": len(g)}
        for c in ["ap", "person_ap", "recall@0.5%", "stage_a_ap", "stage_b_auc", "case_recall@0.5%", *ty_cols]:
            r[c] = g[c].mean()
        if model != BASE:
            shared = sorted(set(g.index) & set(base.index))
            r["paired_seeds"] = len(shared)
            where = []
            for c in ["ap", "stage_a_ap", "stage_b_auc"]:
                d = g.loc[shared, c].to_numpy() - base.loc[shared, c].to_numpy()
                r[f"d_{c}"] = d.mean()
                r[f"wins_{c}"] = f"{int((d > 0).sum())}/{len(d)}"
                if c != "ap" and abs(d.mean()) >= MIN_DIFF[c] and (np.all(d > 0) or np.all(d < 0)):
                    where.append(("A" if c == "stage_a_ap" else "B") + ("+" if d.mean() > 0 else "-"))
            r["where"] = " ".join(where) or "neither"
        rows.append(r)
    t = pd.DataFrame(rows)
    order = {BASE: 0}
    t["_o"] = t["model"].map(lambda m: order.get(m, 1))
    return t.sort_values(["_o", "view", "model"]).drop(columns="_o").reset_index(drop=True)


def fmt(t: pd.DataFrame) -> pd.DataFrame:
    f = t.copy()
    for c in f.columns:
        if c.startswith("d_"):
            f[c] = f[c].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")
        elif f[c].dtype.kind == "f":
            f[c] = f[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    return f.fillna("")


def main() -> None:
    df = load()
    if df.empty:
        raise SystemExit("no wp9 runs found")
    t = table(df)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "wp9_ablations.csv", index=False)
    f = fmt(t)
    short = ["model", "view", "n_seeds", "ap", "d_ap", "wins_ap", "stage_a_ap", "d_stage_a_ap", "stage_b_auc",
             "d_stage_b_auc", "wins_stage_b_auc", "where", "person_ap", "case_recall@0.5%",
             *[c for c in f.columns if c.startswith("ty_")]]
    f = f[[c for c in short if c in f.columns]]
    (OUT / "wp9_ablations.md").write_text(ev.to_markdown(f), encoding="utf-8")
    (OUT / "wp9_ablations.tex").write_text(ev.to_latex(f), encoding="utf-8")
    print(f.to_string(index=False))


if __name__ == "__main__":
    main()
