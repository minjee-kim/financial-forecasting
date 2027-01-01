# Statistical vs. Machine Learning Methods for Financial Forecasting

Predicting next-day SPY ETF log returns using historical price and volume data (2010–2026).

**[Download the full analysis (HTML)](https://github.com/minjee-kim/financial-forecasting/raw/refs/heads/main/analysis.html)** and open it in your browser.

## Models

- **Statistical benchmarks:** Simple Average, Student's $t$, Cauchy; fixed and 252-day rolling estimates
- **Linear:** OLS, Ridge, LASSO
- **Machine learning:** Random forest, gradient boosting

The models use 14 candidate price- and volume-based features, a chronological 60/20/20 split, and five-fold time-series cross-validation for hyperparameter tuning.

![SPY 5-day and 20-day rolling momentum](figures/rolling_momentum.svg)

## Results

![Validation out-of-sample R-squared by model](figures/validation_oos_r2.svg)

On the **2020–2023 validation period** (838 observations), Ridge had the lowest RMSE (**0.015338**) versus **0.015346** for the simple average. Its out-of-sample $R^2$ was just **0.0010**. Rolling Student's $t$ had the lowest MAE (**0.010244**), and random forest had the highest directional accuracy (**54.65%**).

**None of the more complex methods meaningfully improved next-day return forecasts over the simple average.**

## Code

[Research notebook](analysis.ipynb) · [Model implementations](src/models/) · Python, pandas, SciPy, scikit-learn, matplotlib, yfinance.
