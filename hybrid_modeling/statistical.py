"""Fit a shared ARIMA(X) baseline and generate causal forecasts within each lap."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from arima_modeling.experiments import add_track_difficulty, add_tyre_features
from lstm_modeling.telemetry import SAMPLE_HZ

NEXT_BASELINE = "NextStatisticalSpeed_kmh"
CURRENT_BASELINE = "StatisticalSpeed_kmh"
EXOGENOUS = ["PreviousICC", "TyreLife", "Compound_HARD"]


def add_exogenous(telemetry: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    if "Round" in telemetry:
        tracks = pd.read_csv(data_dir / "interpolated_curvature.csv")
        tyres = pd.read_csv(data_dir / "laps_clean.csv")
        telemetry = telemetry.merge(
            tyres[["GrandPrix", "LapNumber", "TyreLife", "Compound"]],
            on=["GrandPrix", "LapNumber"], how="left", validate="many_to_one",
        )
        telemetry["Compound_HARD"] = telemetry["Compound"].eq("HARD").astype(float)
        for gp, race in telemetry.groupby("GrandPrix"):
            track = tracks.loc[tracks.GrandPrix.eq(gp)].sort_values("s")
            telemetry.loc[race.index, "ICC"] = np.interp(race.Distance, track.s, track.ICC)
    else:
        raw_path = data_dir / "arima" / "reference_driver_all_laps_telemetry.csv"
        drivers = pd.read_csv(raw_path, usecols=["Driver"])["Driver"].dropna().unique()
        if len(drivers) != 1:
            raise ValueError("ARIMAX requires telemetry from exactly one reference driver.")
        telemetry = add_track_difficulty(telemetry, data_dir / "interpolated_curvature.csv")
        telemetry = add_tyre_features(telemetry, data_dir / "laps_clean.csv", drivers[0])
    previous_icc = telemetry.groupby("LapID")["ICC"].shift()
    telemetry["PreviousICC"] = previous_icc.fillna(telemetry["ICC"])
    if not np.isfinite(telemetry[EXOGENOUS].to_numpy(dtype=float)).all():
        raise ValueError("ARIMAX inputs contain non-finite track or tyre values.")
    return telemetry


def continuous_runs(frame: pd.DataFrame):
    for _, lap in frame.groupby("LapID", sort=False):
        regular = np.isclose(np.diff(lap["Time_s"]), 1 / SAMPLE_HZ, rtol=0, atol=1e-4)
        boundaries = [0, *(np.flatnonzero(~regular) + 1), len(lap)]
        for start, stop in zip(boundaries, boundaries[1:]):
            yield lap.iloc[start:stop]


@dataclass
class StatisticalBaseline:
    fitted: object
    speed_mean: float
    columns: list[str]
    exog_mean: np.ndarray
    exog_scale: np.ndarray

    def exog(self, frame: pd.DataFrame) -> np.ndarray | None:
        if not self.columns:
            return None
        return (frame[self.columns].to_numpy(dtype=float) - self.exog_mean) / self.exog_scale

    def forecasts(self, frame: pd.DataFrame) -> pd.DataFrame:
        forecasts = []
        next_forecasts = []
        indexes = []
        for run in continuous_runs(frame):
            speed = run["Speed"].to_numpy(dtype=float)
            if len(run) > 1:
                applied = self.fitted.apply(speed - self.speed_mean, exog=self.exog(run), refit=False)
                predicted = np.asarray(applied.fittedvalues) + self.speed_mean
            else:
                predicted = np.full(1, self.speed_mean)
            forecasts.append(predicted)
            # The last row of each run has no next target and will never enter a valid history.
            next_forecasts.append(np.concatenate((predicted[1:], [np.nan])))
            indexes.append(run.index.to_numpy())

        result = frame.copy()
        indexes = np.concatenate(indexes)
        result.loc[indexes, CURRENT_BASELINE] = np.concatenate(forecasts)
        result.loc[indexes, NEXT_BASELINE] = np.concatenate(next_forecasts)
        return result

    def checkpoint_config(self, order: tuple[int, int, int]) -> dict:
        return {
            "statistical_order": list(order),
            "statistical_parameters": dict(zip(self.fitted.param_names, self.fitted.params.tolist())),
            "statistical_speed_mean": self.speed_mean,
            "statistical_exogenous": self.columns,
            "exogenous_mean": self.exog_mean.tolist(),
            "exogenous_scale": self.exog_scale.tolist(),
            "statistical_converged": bool(self.fitted.mle_retvals.get("converged", False)),
        }


def fit_baseline(
    train: pd.DataFrame, order: tuple[int, int, int], lookback: int, use_exogenous: bool,
) -> StatisticalBaseline:
    columns = [column for column in EXOGENOUS if train[column].std() > 0] if use_exogenous else []
    if use_exogenous and not columns:
        raise ValueError("ARIMAX requires at least one exogenous feature that varies on the training laps.")
    covariates = train[columns].to_numpy(dtype=float)
    mean = covariates.mean(axis=0)
    scale = covariates.std(axis=0)
    speed_mean = float(train["Speed"].mean())
    gap = max(*order, lookback)
    speed_parts = []
    exog_parts = []
    for run in continuous_runs(train):
        if speed_parts:
            speed_parts.append(np.full(gap, np.nan))
            if columns:
                exog_parts.append(np.zeros((gap, len(columns))))
        speed_parts.append(run["Speed"].to_numpy(dtype=float) - speed_mean)
        if columns:
            exog_parts.append((run[columns].to_numpy(dtype=float) - mean) / scale)

    fitted = ARIMA(
        np.concatenate(speed_parts),
        exog=np.concatenate(exog_parts) if columns else None,
        order=order,
        trend="n",
    ).fit(method_kwargs={"maxiter": 100}, low_memory="Round" in train)
    return StatisticalBaseline(fitted, speed_mean, columns, mean, scale)


def restore_baseline(config: dict) -> StatisticalBaseline:
    columns = config["statistical_exogenous"]
    # Create the statsmodels state-space specification, then load the saved
    # coefficients by name. The placeholder series is never used for forecasts.
    order = tuple(config["statistical_order"])
    size = 2 + sum(order)
    exog = np.repeat(np.arange(size, dtype=float)[:, None], len(columns), axis=1)
    specification = ARIMA(
        np.zeros(size),
        exog=exog if columns else None,
        order=order,
        trend="n",
    )
    saved = config["statistical_parameters"]
    fitted = specification.filter([saved[name] for name in specification.param_names])
    return StatisticalBaseline(
        fitted, config["statistical_speed_mean"], columns,
        np.asarray(config["exogenous_mean"]), np.asarray(config["exogenous_scale"]),
    )
