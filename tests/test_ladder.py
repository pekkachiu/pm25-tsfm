import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from pm25.config import DM_PAIRS, GAP_LADDER
from pm25.evaluation.ladder import ladder_table, plot_gap_ladder

STEPS = (("A", "m1", "b"), ("B", "m2", "b"))


def _dm(pcts, pvals, lead=24):
    return pd.DataFrame({
        "model": ["m1", "m2", "m1"], "baseline": ["b", "b", "b"], "lead": [lead, lead, 1],
        "mean_diff": 0.1, "dm_stat": 1.0, "p_value": [*pvals, 0.5], "n": 100,
        "pct_change": [*pcts, 99.0],
    })


def test_ladder_table_one_row_per_year_and_step():
    table = ladder_table({2025: _dm([6.8, -2.8], [0.0, 0.008]),
                          2024: _dm([8.6, -1.5], [0.0, 0.156])}, STEPS, lead=24)
    assert list(table.columns) == ["year", "step", "label", "model", "baseline",
                                   "pct_change", "p_value", "significant"]
    assert len(table) == 4
    row = table[(table["year"] == 2024) & (table["step"] == 1)].iloc[0]
    assert row["label"] == "B" and row["pct_change"] == -1.5
    assert not row["significant"]
    assert table[(table["year"] == 2025) & (table["step"] == 1)].iloc[0]["significant"]


def test_ladder_table_uses_requested_lead():
    table = ladder_table({2025: _dm([6.8, -2.8], [0.0, 0.0])}, STEPS[:1], lead=1)
    assert table["pct_change"].tolist() == [99.0]
    # m2 has no lead-1 test -> a missing pair is an error, not a silent gap
    with pytest.raises(ValueError, match="m2"):
        ladder_table({2025: _dm([6.8, -2.8], [0.0, 0.0])}, STEPS, lead=1)


def test_ladder_table_missing_pair_raises():
    with pytest.raises(ValueError, match="m2 vs b"):
        ladder_table({2025: _dm([6.8, -2.8], [0.0, 0.0]).iloc[[0]]}, STEPS, lead=24)


def test_ladder_table_duplicate_pair_raises():
    dm = _dm([6.8, -2.8], [0.0, 0.0])
    with pytest.raises(ValueError, match="m1 vs b"):
        ladder_table({2025: pd.concat([dm, dm.iloc[[0]]])}, STEPS, lead=24)


def test_plot_gap_ladder_writes_png(tmp_path):
    table = ladder_table({2025: _dm([6.8, -2.8], [0.0, 0.008]),
                          2024: _dm([8.6, -1.5], [0.0, 0.156])}, STEPS, lead=24)
    path = plot_gap_ladder(table, tmp_path / "ladder.png")
    assert path.exists() and path.stat().st_size > 0


def test_every_ladder_step_is_a_dm_pair():
    assert {(m, b) for _, m, b in GAP_LADDER} <= set(DM_PAIRS)


def test_label_above_peaks_and_below_valleys():
    import numpy as np

    from pm25.evaluation.ladder import label_above

    assert label_above(np.array([6.8, 3.1, 5.4, -2.8])).tolist() == [True, False, True, False]
    assert label_above(np.array([1.0])).tolist() == [True]
    # a valley that is still above the other series keeps its label above
    assert label_above(np.array([8.6, 5.0, 5.0, -1.5]),
                       np.array([6.8, 3.1, 5.4, -2.8])).tolist() == [True, True, True, True]
    # with another series, labels go away from it even at a peak; near-ties (step 3) use
    # the peak rule so both labels sit above, on opposite sides
    assert label_above(np.array([6.8, 3.1, 5.4, -2.8, -2.6]),
                       np.array([8.6, 5.0, 5.0, -1.5, -1.6])).tolist() == [
        False, False, True, False, False]
