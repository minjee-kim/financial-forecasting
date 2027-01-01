
import numpy as np
from scipy import stats


def fit_predict(X_train, y_train, X_test):
    """Fit a Cauchy distribution and predict its location."""

    y = np.asarray(y_train, dtype=float)

    if y.ndim != 1 or len(y) == 0 or not np.isfinite(y).all():
        raise ValueError("y_train must be a nonempty, finite 1D array.")

    # Fit in percentage units
    loc, scale = stats.cauchy.fit(y * 100)

    # Convert back to log-return units
    predictions = np.full(len(X_test), loc / 100)

    return predictions



def rolling_predict(returns, forecast_dates, window=252):
    """Rolling Cauchy location forecasts."""

    predictions = []

    for date in forecast_dates:
        history = returns.loc[:date].dropna().tail(window)

        if len(history) < window:
            raise ValueError(f"Insufficient history for {date}")

        loc, scale = stats.cauchy.fit(
            history.to_numpy() * 100
        )

        predictions.append(loc / 100)

    return np.asarray(predictions)
