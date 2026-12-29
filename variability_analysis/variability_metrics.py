# Adapt glucose variability metrics to within-lap speed profiles at 100 Hz. Definitions follow
# Fabris et al. (2019), PLOS ONE 14(5):e0225817 (MAGE, CONGA, GFI, TU100 and AO140). Reference
# implementation for CONGA and GFI: https://github.com/martinrivero15/cgm-variability-analysis.
import numpy as np

FACTOR_DOWNSAMPLING = 20
# Downsample from 100 Hz to 5 Hz for transition-based metrics.


def downsample(x, factor=FACTOR_DOWNSAMPLING):
    """Take one sample per factor. Transition-based CONGA and GFI use 5 Hz data for
    comparability across laps.
    """
    x = np.asarray(x, dtype=float)
    return x[::factor]


# Conventional metrics.
def conventional_metrics(x):
    x = np.asarray(x, dtype=float)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    cv_pct = float(sd / mean * 100.0) if mean != 0 else float("nan")
    return {'MeanSpeed': mean, "SD_Speed": sd, "CV_Speed_pct": cv_pct}


# Sequential metrics.
def _turning_point_indices(x):
    """Return the indices of direction changes in the speed series, including its
    endpoints.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return np.arange(n)

    signs = np.sign(np.diff(x))
    # Carry the previous slope sign through flat segments to avoid false turning points from
    # numerical noise.
    for i in range(1, len(signs)):
        if signs[i] == 0:
            signs[i] = signs[i - 1]

    changes = np.where(np.diff(signs) != 0)[0] + 1  # Turning point index in x.
    return np.unique(np.concatenate(([0], changes, [n - 1])))


def mage(x, k=1.0):
    """Average the magnitude of speed excursions between successive turning points that
    exceed one standard deviation.
    """
    x = np.asarray(x, dtype=float)
    sd = np.std(x, ddof=1)
    threshold = k * sd

    turning_points = _turning_point_indices(x)
    if len(turning_points) < 2:
        return float("nan")

    amplitudes = np.abs(np.diff(x[turning_points]))
    excursions = amplitudes[amplitudes > threshold]
    return float(excursions.mean()) if len(excursions) > 0 else 0.0


def conga(x, lag=20):
    """Calculate the sample standard deviation of speed differences at the chosen time lag."""
    x = np.asarray(x, dtype=float)
    if len(x) <= lag:
        return float("nan")
    diffs = x[lag:] - x[:-lag]
    return float(np.std(diffs, ddof=1))


def gfi(x):
    """Calculate the mean absolute difference between consecutive speed samples, reported
    as IFV/GFI.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan")
    return float(np.mean(np.abs(np.diff(x))))


# Speed threshold metrics adapted from TU100 and AO140.
def speed_threshold_metrics(x, threshold_lower, threshold_upper, dt=0.01):
    """Calculate time below the lower speed threshold and integrate excess speed above the
    upper threshold. Thresholds use the 25th and 75th percentiles by default. The
    integrated excess is expressed in metres.
    """
    x = np.asarray(x, dtype=float)
    time_lower_pct = float(np.mean(x < threshold_lower) * 100.0)
    excess_kmh = np.clip(x - threshold_upper, 0.0, None)
    area_above_m = float(np.sum(excess_kmh / 3.6) * dt)
    return {"TB_p25_pct": time_lower_pct, "AS_p75_m": area_above_m}


# Combine all metrics for one lap.
def calculate_all_metrics(speed, threshold_lower, threshold_upper, dt=0.01, factor_downsampling=FACTOR_DOWNSAMPLING):
    """Combine conventional and threshold-based metrics for one lap. Downsample for metrics
    that depend on the spacing between successive samples.
    """
    speed = np.asarray(speed, dtype=float)
    speed_5hz = downsample(speed, factor_downsampling)

    result = {}
    result.update(conventional_metrics(speed))
    result["MAGE"] = mage(speed)
    result.update(speed_threshold_metrics(speed, threshold_lower, threshold_upper, dt=dt))

    result["CONGA"] = conga(speed_5hz)
    result["IFV_GFI"] = gfi(speed_5hz)

    return result
