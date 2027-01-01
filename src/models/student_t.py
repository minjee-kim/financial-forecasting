
import numpy as np
from scipy import stats


def fit_predict(X_train, y_train, X_test):
    """Fit a Student's t distribution and predict its location."""

    y = np.asarray(y_train, dtype=float)

    if y.ndim != 1 or len(y) == 0 or not np.isfinite(y).all():
        raise ValueError("y_train must be a nonempty, finite 1D array.")

    # Fit in percentage units for numerical stability
    df, loc, scale = stats.t.fit(y * 100)

    # Convert location back to log-return units
    predictions = np.full(len(X_test), loc / 100)

    return predictions


def rolling_predict(returns, forecast_dates, window=252):
    """
    Forecast next-day returns using rolling Student's t MLE.

    Parameters
    ----------
    returns : pd.Series
        Historical daily returns, indexed by trading date.
    forecast_dates : pd.Index
        Dates at which forecasts are issued.
    window : int
        Number of past returns used for fitting.

    Returns
    -------
    np.ndarray
        Rolling Student's t location forecasts.
    """

    predictions = []

    for date in forecast_dates:
        # Historical returns available through forecast date
        history = returns.loc[:date].dropna().tail(window)

        if len(history) < window:
            raise ValueError(f"Insufficient history for {date}")

        df, loc, scale = stats.t.fit(history.to_numpy() * 100)

        predictions.append(loc / 100)

    return np.asarray(predictions)
