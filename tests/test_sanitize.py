import pandas as pd
import pytest

from amlgnn.sanitize import SANITISED_COLUMNS, assert_clean, forbidden_names, sanitised_view


def test_whitelist_is_clean():
    assert_clean(SANITISED_COLUMNS)


@pytest.mark.parametrize("name", [
    "amount_raw", "amount_recv_raw", "zero_fee", "ts", "raw_row", "y", "injected",
    "comp_id", "typology", "T_fee_ratio", "T_log1p_amount_recv_raw", "decimals_gt2", "P_zero_fee_rate",
])
def test_forbidden_detected(name):
    with pytest.raises(ValueError, match=name):
        assert_clean(["T_log1p_amount", name])


def test_allowed_derived_names():
    assert forbidden_names(["T_log1p_amount", "T_hour_sin", "T_cross_currency", "row_id", "split"]) == []


def test_sanitised_view_drops_raw_columns():
    df = pd.DataFrame({c: [0] for c in SANITISED_COLUMNS} | {"amount_raw": [1.0], "y": [0]})
    out = sanitised_view(df)
    assert list(out.columns) == list(SANITISED_COLUMNS)
    assert_clean(out)
