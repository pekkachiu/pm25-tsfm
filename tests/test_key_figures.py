import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from pm25.evaluation.key_figures import (
    aci_table,
    plot_aci_coverage,
    plot_station_gap,
    station_gap_table,
)

TIMES = pd.date_range("2025-01-01", periods=200, freq="h", tz="Asia/Taipei")


def _preds(station, model, err, lead=24, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.uniform(5, 40, len(TIMES))
    noise = rng.normal(0, 0.3, len(TIMES))
    return pd.DataFrame({"station": station, "model": model, "lead": lead,
                         "target_time": TIMES, "y": y, "q50": y + err + noise})


def _two_stations():
    return pd.concat([
        _preds("古亭", "m", 1.0), _preds("古亭", "b", 2.0),  # model better
        _preds("屏東", "m", 2.0, seed=1), _preds("屏東", "b", 2.0, seed=1),  # tie
        _preds("古亭", "m", 9.0, lead=1),  # other lead ignored
    ], ignore_index=True)


def test_station_gap_table_pct_and_significance():
    table = station_gap_table({2025: _two_stations()}, "m", "b", lead=24,
                              stations=("古亭", "屏東"))
    assert list(table.columns) == ["year", "station", "station_en", "region", "pct_change",
                                   "p_value", "significant"]
    gu = table[table["station"] == "古亭"].iloc[0]
    assert gu["station_en"] == "Guting" and gu["region"] == "northern"
    assert gu["pct_change"] == pytest.approx(-50, abs=3)
    assert gu["significant"]
    pt = table[table["station"] == "屏東"].iloc[0]
    assert abs(pt["pct_change"]) < 3


def test_station_gap_table_keeps_station_order():
    table = station_gap_table({2025: _two_stations(), 2024: _two_stations()}, "m", "b",
                              lead=24, stations=("屏東", "古亭"))
    assert list(table["station"]) == ["屏東", "古亭", "屏東", "古亭"]
    assert list(table["year"]) == [2025, 2025, 2024, 2024]


def test_station_gap_table_missing_model_raises():
    with pytest.raises(ValueError, match="古亭"):
        station_gap_table({2025: _preds("古亭", "b", 2.0)}, "m", "b", lead=24,
                          stations=("古亭",))


def test_plot_station_gap_writes_png(tmp_path):
    table = station_gap_table({2025: _two_stations(), 2024: _two_stations()}, "m", "b",
                              lead=24, stations=("古亭", "屏東"))
    path = plot_station_gap(table, tmp_path / "s.png", lead=24)
    assert path.exists() and path.stat().st_size > 0


def _calib(cov_raw, cov_aci, width_raw=10.0, width_aci=11.0):
    return pd.DataFrame({
        "model": ["m", "m", "other"], "lead": [24, 1, 24],
        "coverage_raw": [cov_raw, 0.5, 0.5], "coverage_aci": [cov_aci, 0.5, 0.5],
        "width_raw": [width_raw, 1.0, 1.0], "width_aci": [width_aci, 1.0, 1.0],
    })


def test_aci_table_rows_and_width_change():
    table = aci_table({2025: _calib(0.75, 0.80), 2024: _calib(0.72, 0.79, 10.0, 12.0)},
                      {"m": "Model M"}, lead=24)
    assert list(table.columns) == ["year", "model", "label", "coverage_raw", "coverage_aci",
                                   "width_change_pct"]
    assert len(table) == 2
    row = table[table["year"] == 2024].iloc[0]
    assert row["label"] == "Model M" and row["coverage_raw"] == 0.72
    assert row["width_change_pct"] == pytest.approx(20.0)


def test_aci_table_missing_model_raises():
    with pytest.raises(ValueError, match="missing"):
        aci_table({2025: _calib(0.75, 0.8)}, {"absent": "X"}, lead=24)


def test_plot_aci_coverage_writes_png(tmp_path):
    table = aci_table({2025: _calib(0.75, 0.80), 2024: _calib(0.72, 0.79)},
                      {"m": "Model M"}, lead=24)
    path = plot_aci_coverage(table, tmp_path / "a.png", lead=24)
    assert path.exists() and path.stat().st_size > 0
