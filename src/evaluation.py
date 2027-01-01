
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


def evaluate(y_true, y_pred, baseline_pred):
    """Evaluate validation or test forecasting performance."""

    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    baseline_pred = np.asarray(baseline_pred, dtype=float).ravel()

    if not (len(y_true) == len(y_pred) == len(baseline_pred)):
        raise ValueError("Prediction and target lengths must match.")

    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    if not all(np.isfinite(a).all()
               for a in (y_true, y_pred, baseline_pred)):
        raise ValueError("Evaluation arrays must be finite.")

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    sse_model = np.sum((y_true - y_pred) ** 2)
    sse_baseline = np.sum((y_true - baseline_pred) ** 2)

    if sse_baseline == 0:
        raise ValueError("Baseline squared error is zero.")

    r2_oos = 1 - sse_model / sse_baseline

    # Zero forecasts count as neither positive nor negative
    directional_accuracy = np.mean(
        np.sign(y_true) == np.sign(y_pred)
    )

    return {
        "RMSE": rmse,
        "MAE": mae,
        "OOS R2": r2_oos,
        "Directional Accuracy": directional_accuracy
    }
