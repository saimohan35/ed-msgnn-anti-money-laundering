import numpy as np
import pandas as pd

from amlgnn import errors as er


def test_flag_top_takes_ceil_of_budget():
    s = np.array([0.9, 0.1, 0.5, 0.7])
    f = er.flag_top(s, np.arange(4), frac=0.3)  # ceil(1.2) = 2
    assert f.tolist() == [True, False, False, True]


def test_prior_activity_counts_strictly_earlier_as_sender_or_receiver():
    ts = pd.to_datetime(["2025-01-01 00:00", "2025-01-01 00:00", "2025-01-01 00:01", "2025-01-01 00:02"])
    tx = pd.DataFrame({"ts": ts, "src": [1, 2, 3, 1], "dst": [2, 1, 1, 3]})
    # row 0/1 same time: nothing earlier; row 2: acc 3 never seen; row 3: acc 1 in rows 0,1,2
    assert er.prior_activity(tx, "src").tolist() == [0, 0, 0, 3]
    assert er.prior_activity(tx, "dst").tolist() == [0, 0, 2, 1]


def test_band_labels():
    lab = er.band_labels(np.array([0, 1, 4, 5, 99, 100, 5000]), (0, 1, 5, 20, 100), integer=True)
    assert lab.tolist() == ["0", "1–4", "1–4", "5–19", "20–99", "100+", "100+"]
    assert er.band_labels(np.array([3.5]), (0, 10))[0] == "0–10"


def test_miss_and_alert_tables():
    d = pd.DataFrame({"y": [1, 1, 1, 0, 0], "flagged": [True, False, True, True, False],
                      "typology": ["pair", "pair", "cycle", "", ""]})
    m = er.miss_table(d, "typology").set_index("level")
    assert m.loc["pair", "recall"] == 0.5 and m.loc["cycle", "missed"] == 0
    a = er.alert_table(d, "typology").set_index("level")
    assert a.loc["", "fp"] == 1 and a["alerts"].sum() == 3


def test_rank_percentile_top_is_zero():
    r = er.rank_percentile(np.array([0.2, 0.9, 0.5, 0.1]), np.arange(4))
    assert r.tolist() == [50.0, 0.0, 25.0, 75.0]
