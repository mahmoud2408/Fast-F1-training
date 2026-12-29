# Fit ARIMA or ARIMAX, select orders on development data, and evaluate one-step-ahead forecasts
# on test data. Statsmodels uses the same state-space engine for both models. Pass exogenous
# features to fit ARIMAX.
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

ORDER_ARIMA = (5, 1, 0)


def _standardize_exog(exog_fit, *other_exog):
    """Standardize each feature using the means and sample standard deviations from the fit
    set. Apply the same statistics to the other sets. Constant features use a scale of
    one. Scaling keeps the track difficulty, tyre age, and compound indicator on
    comparable numerical scales.
    """
    exog_fit = pd.DataFrame(exog_fit).reset_index(drop=True)
    mean = exog_fit.mean()
    std_dev = exog_fit.std().replace(0, 1)
    result = [(exog_fit - mean) / std_dev]
    for other in other_exog:
        other = pd.DataFrame(other).reset_index(drop=True)
        result.append((other - mean) / std_dev)
    return tuple(result)

def _remove_constant_exog(order, exog_train, exog_test, tol=1e-8):
    """When d is zero, Statsmodels includes an intercept and rejects an additional constant
    regressor. Drop features that are constant in either window, keeping the design
    matrices aligned for fit and extend. If no features remain, use the univariate model
    for this split.
    """
    if order[1] != 0 or exog_train is None:
        return exog_train, exog_test
    columns = [
        c for c in exog_train.columns
        if exog_train[c].std() >= tol and exog_test[c].std() >= tol
    ]
    if len(columns) == len(exog_train.columns):
        return exog_train, exog_test
    if not columns:
        return None, None
    return exog_train[columns], exog_test[columns]


CANDIDATES_ARIMA = [
    (2, 1, 0),
    (3, 1, 0),
    (5, 1, 0),
    (8, 1, 0),
    (5, 1, 1),
    (5, 0, 0),
]


def _walk_forward(train, test, order, exog_train=None, exog_test=None):
    """Fit ARIMA or ARIMAX once on the training series and predict each test sample one
    step ahead. Statsmodels extend continues the Kalman filter from the fitted state,
    incorporating each observation before forecasting the next. It is equivalent to
    appending the actual observations one by one without refitting and processes the
    test sequence in one pass.
    """
    # Statsmodels extend requires the test index to follow the training index.
    train = pd.Series(train).reset_index(drop=True)
    test = pd.Series(np.asarray(test))
    test.index = range(len(train), len(train) + len(test))

    if exog_train is not None:
        # Standardize exogenous features using training statistics for each split. The track
        # difficulty, tyre age, and compound indicator are measured on very different scales.
        exog_train, exog_test = _standardize_exog(exog_train, exog_test)
        exog_test.index = test.index
        exog_train, exog_test = _remove_constant_exog(order, exog_train, exog_test)

    result = ARIMA(train, exog=exog_train, order=order).fit()
    result_extended = result.extend(test, exog=exog_test)

    predictions = result_extended.fittedvalues.to_numpy()
    observations = test.to_numpy()

    errors = predictions - observations
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))

    # Measure R-squared relative to predicting the mean of the test observations.
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((observations - observations.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {
        "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2,
        "n_train": len(train), "n_test": len(test),
        'predictions': predictions, 'observations': observations,
    }


def evaluate_walk_forward(series, order=ORDER_ARIMA, train_frac=0.8, exog=None):
    """Split the series and any aligned features chronologically, fit on the first part,
    and score one-step predictions on the rest.
    """
    n = len(series)
    n_train = int(n * train_frac)
    if n_train < 20 or n - n_train < 5:
        raise ValueError('Too short series for the requested train test.')

    train, test = series.iloc[:n_train], series.iloc[n_train:]
    if exog is not None:
        exog_train, exog_test = exog.iloc[:n_train], exog.iloc[n_train:]
    else:
        exog_train = exog_test = None
    return _walk_forward(train, test, order, exog_train, exog_test)


def search_candidate_orders(series_development, candidates=CANDIDATES_ARIMA, train_frac=0.8, exog_development=None):
    """Evaluate candidate ARIMA orders on the development split with walk-forward
    validation and return the lowest-error order and its metrics.
    """
    rows = []
    for order in candidates:
        try:
            metrics = evaluate_walk_forward(series_development, order=order, train_frac=train_frac, exog=exog_development)
            rows.append({
                'Order': str(order), "MAE": metrics["MAE"], "MSE": metrics["MSE"],
                "RMSE": metrics["RMSE"], "R2": metrics["R2"],
            })
        except Exception as e:
            print(f"   Order {order} skipped: {e}")

    df_results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    best_order = candidates[[str(o) for o in candidates].index(df_results.iloc[0]['Order'])]
    return best_order, df_results


def _aic(series, order, exog=None):
    """Fit a candidate to the full input series and return its AIC. Return infinity if the
    fit fails.
    """
    if exog is not None:
        (exog,) = _standardize_exog(exog)
        exog, _ = _remove_constant_exog(order, exog, exog)
    try:
        return ARIMA(series, exog=exog, order=order).fit().aic
    except Exception:
        return np.inf


def search_arima_order(series_development, exog_development=None, order_seed=(2, 1, 2),
                             p_max=8, q_max=3, d_candidates=(0, 1)):
    """Search neighboring ARIMA orders by AIC, following a simplified version of the
    Hyndman and Khandakar (2008) method. Evaluate changes in p, q, and d on the full
    development set, cache each candidate's AIC, and move to the best neighbor while it
    improves the score. Evaluate the selected order with walk-forward predictions within
    the development set. The test data is held out throughout this search.
    """
    visited = {}
    trace_rows = []

    def evaluate(order, step):
        if order in visited:
            return visited[order]
        p, d, q = order
        if p < 0 or q < 0 or p > p_max or q > q_max or d not in d_candidates:
            aic = np.inf
        else:
            aic = _aic(series_development, order, exog_development)
        visited[order] = aic
        trace_rows.append({'Step': step, 'Order': str(order), "AIC": aic})
        return aic

    actual = order_seed
    aic_actual = evaluate(actual, 0)
    step = 1
    while True:
        p, d, q = actual
        neighbors = {
            (p + 1, d, q), (p - 1, d, q),
            (p, d, q + 1), (p, d, q - 1),
            (p + 1, d, q + 1), (p - 1, d, q - 1),
        }
        neighbors |= {(p, other_d, q) for other_d in d_candidates if other_d != d}
        neighbors.discard(actual)

        results = {v: evaluate(v, step) for v in neighbors}
        step += 1
        best_neighbor = min(results, key=results.get) if results else None
        if best_neighbor is not None and results[best_neighbor] < aic_actual:
            actual, aic_actual = best_neighbor, results[best_neighbor]
        else:
            break

    df_trace = pd.DataFrame(trace_rows).sort_values("AIC").reset_index(drop=True)
    df_trace.insert(1, 'Selected', df_trace['Order'] == str(actual))
    metrics = evaluate_walk_forward(series_development, order=actual, exog=exog_development)
    return actual, df_trace, metrics


def evaluate_generalization(series_train, series_test, order, exog_train=None, exog_test=None):
    """Refit the selected order on all development samples and evaluate one-step forecasts
    on the held-out test data. Optional feature matrices must follow their respective
    speed series.
    """
    return _walk_forward(series_train, series_test, order, exog_train, exog_test)
