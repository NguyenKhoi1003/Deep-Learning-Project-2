import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from task2_metrics_khoinguyen import baseline_predictions, sequence_metrics
from task2_preprocessing_khoinguyen import (
    FEATURE_COLUMNS, clean_hourly, inverse_target, prepare, save_prepared,
)


@pytest.fixture(scope="module")
def real_data():
    return prepare()


def test_real_dst_is_not_averaged_or_interpolated(real_data):
    p = real_data
    assert len(p.ambiguous_rows) == 12
    assert p.data["Production"].isna().sum() == 12
    assert p.data.index.is_unique and p.data.index.is_monotonic_increasing
    assert (np.diff(p.data.index.asi8) == 3_600_000_000_000).all()
    # Spring forward does not introduce a nonexistent physical hour in UTC.
    march = p.data.loc["2024-03-31"]
    assert march["target_observed"].all()


def test_alignment_split_boundaries_and_real_labels(real_data):
    p = real_data
    all_targets = []
    for name, w in p.windows.items():
        bound = p.metadata["splits"][name]
        starts = w["start_positions"]
        assert w["X"].shape[1:] == (24, 5)
        assert w["y"].shape[1:] == (5, 1)
        assert (starts >= bound["start_position"]).all()
        assert (starts + 5 <= bound["stop_position_exclusive"]).all()
        positions = starts[:, None] + np.arange(5)
        assert p.data["target_observed"].to_numpy()[positions].all()
        expected = p.data["Production"].to_numpy()[positions]
        np.testing.assert_allclose(inverse_target(w["y"], p.target_scaler)[..., 0], expected, atol=0.003)
        np.testing.assert_array_equal(w["input_end"] + np.timedelta64(1, "h"), w["forecast_start"])
        np.testing.assert_array_equal(np.diff(w["target_timestamps"], axis=1), np.full((len(starts), 4), np.timedelta64(1, "h")))
        all_targets.append(set(positions.ravel()))
    assert all_targets[0].isdisjoint(all_targets[1])
    assert all_targets[1].isdisjoint(all_targets[2])
    assert all_targets[0].isdisjoint(all_targets[2])
    # First validation forecast can use the last 24 observed training hours.
    assert p.windows["validation"]["start_positions"][0] == p.metadata["splits"]["validation"]["start_position"]


def test_scaler_cannot_learn_future_extremes(tmp_path):
    times = pd.date_range("2023-01-01", periods=200, freq="h")
    raw = pd.DataFrame({"Date": times.strftime("%m/%d/%Y"), "Start_Hour": times.hour,
                        "Production": np.arange(200, dtype=float)})
    path = tmp_path / "synthetic.csv"
    raw.to_csv(path, index=False)
    original = prepare(path, timezone="UTC")
    raw.loc[140:, "Production"] += 1_000_000
    raw.to_csv(path, index=False)
    changed = prepare(path, timezone="UTC")
    np.testing.assert_array_equal(original.target_scaler.data_max_, changed.target_scaler.data_max_)
    np.testing.assert_array_equal(original.windows["train"]["X"], changed.windows["train"]["X"])
    assert changed.scaled.iloc[140]["Production"] > 1  # no clipping future extremes
    first = original.windows["train"]
    np.testing.assert_allclose(inverse_target(first["X"][0, :, :1], original.target_scaler).ravel(), np.arange(24), atol=1e-5)
    np.testing.assert_allclose(inverse_target(first["y"][0], original.target_scaler).ravel(), np.arange(24, 29), atol=1e-5)


def test_missing_input_excludes_whole_window(real_data):
    p = real_data
    for w in p.windows.values():
        positions = w["start_positions"][:, None] + np.arange(-24, 5)
        assert np.isfinite(p.data[FEATURE_COLUMNS].to_numpy()[positions]).all()


def test_save_and_reload_is_self_contained(real_data, tmp_path):
    import joblib
    save_prepared(real_data, tmp_path)
    scaler = joblib.load(tmp_path / "target_scaler.joblib")
    with np.load(tmp_path / "validation_windows.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["X"], real_data.windows["validation"]["X"])
        np.testing.assert_allclose(inverse_target(saved["y"], scaler), inverse_target(real_data.windows["validation"]["y"], real_data.target_scaler))


def test_metrics_match_sklearn_by_horizon():
    rng = np.random.default_rng(42)
    truth = rng.normal(100, 20, size=(100, 5, 1))
    prediction = truth + rng.normal(3, 5, size=truth.shape)
    report = sequence_metrics(truth, prediction)
    for h in range(5):
        t, f = truth[:, h, 0], prediction[:, h, 0]
        row = report.loc[f"h{h + 1}"]
        assert row.R2 == pytest.approx(r2_score(t, f))
        assert row.NSE == row.R2
        assert row.MAE == pytest.approx(mean_absolute_error(t, f))
        assert row.RMSE == pytest.approx(root_mean_squared_error(t, f))
    assert report.loc["pooled_pairs", "RMSE"] == pytest.approx(root_mean_squared_error(truth.ravel(), prediction.ravel()))


def test_metrics_constant_target_and_invalid_predictions():
    report = sequence_metrics(np.ones((10, 5)), np.ones((10, 5)))
    assert report["R2"].isna().all() and report["NSE"].isna().all()
    assert report["MAE"].eq(0).all()
    with pytest.raises(ValueError):
        sequence_metrics(np.ones((10, 5)), np.full((10, 5), np.nan))
    with pytest.raises(ValueError):
        sequence_metrics(np.ones((10, 5)), np.ones((10, 1)))


def test_baselines_use_only_available_history():
    X = np.arange(48, dtype=np.float32).reshape(2, 24, 1)
    predictions = baseline_predictions(X)
    np.testing.assert_array_equal(predictions["persistence"][0, :, 0], [23] * 5)
    np.testing.assert_array_equal(predictions["seasonal_24h"][0, :, 0], np.arange(5))


def test_unexpected_duplicates_raise():
    raw = pd.DataFrame({"Date": ["01/01/2024"] * 2, "Start_Hour": [0, 0], "Production": [10, 20]})
    with pytest.raises(ValueError, match="Duplicate timestamps"):
        clean_hourly(raw)
