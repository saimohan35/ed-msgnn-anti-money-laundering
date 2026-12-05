"""Shared figure style for the thesis: one font, one palette, one label per model, class and feature.

The font matches the thesis body (Times New Roman, with STIX for mathematics). Colours come from the
Okabe-Ito colour-blind-safe palette, and line figures also vary marker and line style so that they stay
readable in greyscale. Figures carry no title: the thesis caption names the figure.

Every figure is drawn at the width it is printed at (``WIDTH``, the 15 cm text width of the thesis), so that the
font sizes set here are the printed sizes and no text falls below 8 pt.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WIDTH = 15 / 2.54  # inches: printed width of every thesis figure

INK, MUTED, GRID = "#1a1a1a", "#555555", "#e3e3e3"
BLUE, ORANGE, GREEN, VERMILION, PURPLE, SKY, YELLOW, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#8C8C8C")

# Transaction classes (Section 3.3.2).
CLASS_STYLE = {
    "backbone": ("Normal", GREY),
    "companion": ("Injected, not laundering", BLUE),
    "laundering": ("Laundering", VERMILION),
}

# Models: label, colour, marker, line style. Variants of ED-MSGNN share its colour and differ in line style.
MODEL_STYLE = {
    "lgbm_all": ("LightGBM, all features", BLUE, "o", "-"),
    "edmsgnn": ("ED-MSGNN", VERMILION, "s", "-"),
    "edmsgnn_no_beh": ("ED-MSGNN, no behaviour stream", VERMILION, "v", "--"),
    "edmsgnn_surp_none": ("ED-MSGNN, no surprise in flow", VERMILION, "^", ":"),
    "multi_pna_tab": ("Multi-PNA with engineered features", GREEN, "D", "-"),
    "multi_pna": ("Multi-PNA", GREEN, "d", "--"),
    "graph_tf": ("Graph transformer", PURPLE, "P", "-"),
    "seq_pretrained": ("Pretrained sequence model", SKY, "X", "-"),
    "rule_legacy": ("Legacy-style rule score", ORANGE, "h", "-"),
}

# Fusion streams of ED-MSGNN (Section 3.6.2).
STREAM_STYLE = {
    "flow": ("Flow", BLUE),
    "pair": ("Pair", ORANGE),
    "beh": ("Behaviour", GREEN),
    "sem": ("Semantic", PURPLE),
}

# Feature groups (Section 3.5.1).
GROUP_STYLE = {
    "T": ("Transaction", BLUE),
    "P": ("Profile", ORANGE),
    "B": ("Behaviour", GREEN),
    "R": ("Pair history", PURPLE),
    "G": ("Graph", VERMILION),
    "X": ("Same-minute burst", GREY),
}

TYPOLOGY_LABEL = {"self": "Self", "pair": "Pair", "cycle": "Cycle", "fan_out": "Fan-out", "fan_in": "Fan-in",
                  "chain": "Chain", "mixed": "Mixed"}

OPERATION_LABEL = {"inject_intermediary": "Intermediary insertion", "split_account": "Account split",
                   "merge_accounts": "Account merge", "adjust": "Adjust", "mixed": "Mixed"}


def apply() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "patch.linewidth": 0.8,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def panel_label(ax, letter: str) -> None:
    """Panel letter "(a)", "(b)" above the top-left corner of an axis."""
    ax.text(-0.02, 1.03, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold")


def model_line(key: str) -> dict:
    label, color, marker, ls = MODEL_STYLE[key]
    return {"label": label, "color": color, "marker": marker, "ls": ls}


# --------------------------------------------------------------------------- feature names

_SIDE = {"src": "Sender", "dst": "Receiver"}
_T = {
    "T_log_amount": "Amount (log)", "T_log_amount_recv": "Amount received (log)", "T_fee_ratio": "Fee ratio",
    "T_hour_sin": "Hour of day (sine)", "T_hour_cos": "Hour of day (cosine)",
    "T_dow_sin": "Weekday (sine)", "T_dow_cos": "Weekday (cosine)", "T_same_bank": "Same bank",
    "T_src_is_merchant": "Sender is a merchant", "T_dst_is_merchant": "Receiver is a merchant",
    "T_cross_currency": "Cross-currency",
}
_P = {"age": "age", "education": "education", "gender": "gender", "marital": "marital status",
      "occupation": "occupation", "m_type": "merchant type", "m_capital": "merchant capital",
      "m_industry": "merchant industry", "m_status": "merchant status", "m_age_years": "merchant age"}
_B = {"n_prior": "earlier transactions", "n_prior_role": "earlier transactions in the same role",
      "amt_mean": "mean log amount", "amt_std": "s.d. of log amount", "amt_z": "amount z-score, own history",
      "gap_log_s": "time since last transaction (log)",
      "cnt_1d": "transactions, 1 day", "cnt_7d": "transactions, 7 days", "cnt_30d": "transactions, 30 days",
      "sum_1d_log": "amount sum, 1 day (log)", "sum_7d_log": "amount sum, 7 days (log)",
      "sum_30d_log": "amount sum, 30 days (log)", "share_sender": "share of transactions as sender",
      "new_counterparty": "new counterparty", "n_distinct_cp": "distinct counterparties",
      "hour_dev": "hour-of-day deviation"}
_PEER = {"amt_z": "amount z-score, peer group", "fmt_share": "format share, peer group",
         "hour_share": "hour share, peer group"}
_R = {"R_n_prior_pair": "Pair: earlier transactions", "R_gap_log_s": "Pair: time since last transaction (log)",
      "R_ratio_last": "Pair: amount relative to last", "R_ratio_median": "Pair: amount relative to median",
      "R_share_same_dir": "Pair: share in the same direction", "R_dir_flip": "Pair: direction change"}
_G = {"G_src_outdeg_1d": "Sender out-degree, 1 day", "G_src_outdeg_7d": "Sender out-degree, 7 days",
      "G_dst_indeg_1d": "Receiver in-degree, 1 day", "G_dst_indeg_7d": "Receiver in-degree, 7 days",
      "G_src_passthru_1d_lratio": "Sender inflow relative to amount, 1 day",
      "G_dst_out_1d_lratio": "Receiver outflow relative to amount, 1 day",
      "G_reciprocal": "Earlier reverse transaction", "G_twohop_return_7d": "Two-hop return, 7 days",
      "X_burst_pair": "Same-minute transactions, pair", "X_burst_src": "Same-minute transactions, sender",
      "X_burst_dst": "Same-minute transactions, receiver"}


def feature_label(name: str) -> str:
    """Readable name of an engineered feature (Section 3.5.1); unknown names are returned unchanged."""
    if name in _T:
        return _T[name]
    if name.startswith("T_fmt="):
        return f"Format: {name.split('=', 1)[1].lower()}"
    if name in _R:
        return _R[name]
    if name in _G:
        return _G[name]
    parts = name.split("_", 2)
    if len(parts) == 3 and parts[0] == "P" and parts[1] in _SIDE and parts[2] in _P:
        return f"{_SIDE[parts[1]]} {_P[parts[2]]}"
    if name.startswith("B_peer_"):
        side, rest = name[len("B_peer_"):].split("_", 1)
        if side in _SIDE and rest in _PEER:
            return f"{_SIDE[side]} {_PEER[rest]}"
    if len(parts) == 3 and parts[0] == "B" and parts[1] in _SIDE and parts[2] in _B:
        return f"{_SIDE[parts[1]]} {_B[parts[2]]}"
    return name
