import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from pm25.evaluation.ft_diagnosis import (
    contribution_table,
    level_bins,
    level_table,
    plot_ft_diagnosis,
)

EDGES = (15.0, 30.5)


def _preds(y, q50, model, lead=24, station="古亭"):
    n = len(y)
    times = pd.date_range("2025-01-01", periods=n, freq="h", tz="Asia/Taipei")
    q50 = np.asarray(q50, dtype=float)
    return pd.DataFrame({"station": station, "model": model, "lead": lead,
                         "target_time": times, "y": np.asarray(y, dtype=float),
                         "q10": q50 - 5, "q50": q50, "q90": q50 + 5})


def test_level_bins_labels_and_edges():
    bins = level_bins(pd.Series([0, 15, 30.4, 30.5, 99]), EDGES)
    assert list(bins.astype(str)) == ["<15", "15-30.5", "15-30.5", ">=30.5", ">=30.5"]


def test_level_table_bias_mae_share_and_misses():
    y = [10, 10, 20, 40]
    preds = pd.concat([_preds(y, [12, 12, 18, 30], "a"),
                       _preds(y, [10, 10, 20, 40], "b", lead=1)])  # other lead ignored
    table = level_table({2025: preds}, {"a": "Model A"}, lead=24, edges=EDGES)
    assert list(table.columns) == ["year", "model", "label", "level", "share", "bias", "mae",
                                   "above_q90"]
    low = table[table["level"] == "<15"].iloc[0]
    assert low["share"] == pytest.approx(0.5)
    assert low["bias"] == pytest.approx(2.0) and low["mae"] == pytest.approx(2.0)
    high = table[table["level"] == ">=30.5"].iloc[0]
    assert high["bias"] == pytest.approx(-10.0)
    assert high["above_q90"] == pytest.approx(1.0)  # 40 > 30 + 5
    assert table["share"].sum() == pytest.approx(1.0)


def test_level_table_missing_model_raises():
    with pytest.raises(ValueError, match="absent"):
        level_table({2025: _preds([1, 2], [1, 2], "a")}, {"absent": "X"}, lead=24,
                    edges=EDGES)


def test_contribution_table_sums_to_mae_change():
    y = [10, 10, 20, 40]
    preds = pd.concat([_preds(y, [11, 11, 20, 30], "ft"), _preds(y, [13, 13, 20, 36], "zs")])
    table = contribution_table({2025: preds}, "ft", "zs", lead=24, edges=EDGES)
    assert list(table.columns) == ["year", "level", "share", "mae_change", "contribution"]
    # |e| ft = [1,1,0,10], zs = [3,3,0,4] -> diff = [-2,-2,0,6]; mean = 0.5
    assert table["contribution"].sum() == pytest.approx(0.5)
    low = table[table["level"] == "<15"].iloc[0]
    assert low["contribution"] == pytest.approx(-1.0)
    assert low["mae_change"] == pytest.approx(-2.0)
    high = table[table["level"] == ">=30.5"].iloc[0]
    assert high["contribution"] == pytest.approx(1.5)


def test_contribution_table_aligns_on_common_targets():
    ft = _preds([10, 20, 40], [11, 20, 30], "ft")
    zs = _preds([10, 20, 40], [13, 20, 36], "zs").iloc[:2]  # zero-shot misses the last hour
    table = contribution_table({2025: pd.concat([ft, zs])}, "ft", "zs", lead=24, edges=EDGES)
    assert table["share"].sum() == pytest.approx(1.0)
    assert table["contribution"].sum() == pytest.approx(-1.0)  # mean of [-2, 0]


def test_plot_ft_diagnosis_writes_png(tmp_path):
    y = [10, 10, 20, 40, 60]
    by_year = {yr: pd.concat([_preds(y, [12, 12, 18, 30, 40], "a"),
                              _preds(y, [11, 11, 20, 33, 45], "b")]) for yr in (2025, 2024)}
    levels = level_table(by_year, {"a": "A", "b": "B"}, lead=24, edges=(15.0, 30.5, 50.0))
    contrib = contribution_table(by_year, "a", "b", lead=24, edges=(15.0, 30.5, 50.0))
    path = plot_ft_diagnosis(levels, contrib, tmp_path / "d.png", lead=24, pair=("a", "b"))
    assert path.exists() and path.stat().st_size > 0
