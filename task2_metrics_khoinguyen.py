"""Metrics in original target units, by horizon and across origin/horizon pairs."""
import numpy as np
import pandas as pd


def _as_matrix(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite nonempty (N,H) or (N,H,1) arrays")
    return values


def _scores(truth, prediction):
    error = prediction - truth
    sst = np.sum((truth - truth.mean()) ** 2)
    # NSE equals predictive R² for the same observations/weights/aggregation.
    efficiency = 1 - np.sum(error ** 2) / sst if truth.size > 1 and sst > 0 else np.nan
    return {"R2": efficiency, "NSE": efficiency,
            "MAE": np.mean(np.abs(error)), "RMSE": np.sqrt(np.mean(error ** 2)),
            "Bias": np.mean(error)}


def sequence_metrics(y_true, y_pred):
    """Call AFTER inverse scaling. Never calculate R² separately on each 5-point sample.

    pooled_pairs counts overlapping target times once per origin/horizon pair;
    macro_horizons is the arithmetic mean of individual horizon metrics. These
    aggregations are distinct, particularly for RMSE and R²/NSE.
    """
    truth, prediction = _as_matrix(y_true), _as_matrix(y_pred)
    if truth.shape != prediction.shape:
        raise ValueError("Truth and prediction shapes differ")
    rows = {f"h{h + 1}": _scores(truth[:, h], prediction[:, h]) for h in range(truth.shape[1])}
    result = pd.DataFrame.from_dict(rows, orient="index")
    result.loc["macro_horizons"] = result.mean(axis=0, skipna=False)
    result.loc["pooled_pairs"] = _scores(truth.ravel(), prediction.ravel())
    result.index.name = "aggregation"
    return result


def baseline_predictions(X, horizon=5, season=24):
    """Scaled predictions; inverse-transform with the same target scaler as y."""
    X = np.asarray(X)
    if X.ndim != 3 or not np.isfinite(X).all() or horizon < 1:
        raise ValueError("Expected finite (N,lookback,features), positive horizon")
    if X.shape[1] < season or not 1 <= horizon <= season:
        raise ValueError("Seasonal baseline requires lookback>=season>=horizon>=1")
    return {
        "persistence": np.repeat(X[:, -1:, 0], horizon, axis=1)[..., None],
        f"seasonal_{season}h": X[:, -season: -season + horizon if horizon < season else None, :1],
    }
