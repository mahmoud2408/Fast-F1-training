# Compare interpolation intervals of 1, 0.1, and 0.01 seconds to document the pipeline's choice
# of 100 Hz. Run main.py --mode compare-frequencies.
from telemetry import interpolate_telemetry_over_time

FREQUENCIES_S = [1.0, 0.1, 0.01]
COLOR_FREQUENCY = {1.0: "#d62728", 0.1: "#ff7f0e", 0.01: "#1f77b4"}


def summarize_by_frequency(df_lap, frequency_s, window_braking_s=1.5):
    """Summarize sample count, mean sample spacing, and coverage of a 1.5-second braking
    window for one interpolation interval.
    """
    interp = interpolate_telemetry_over_time(df_lap, frequency_s=frequency_s)
    speed_mean_ms = (interp["Speed"].mean()) / 3.6
    distance_mean_m = speed_mean_ms * frequency_s
    points_in_braking = max(1, round(window_braking_s / frequency_s))
    return {
        'SampleInterval_s': frequency_s,
        'SampleFrequency_Hz': round(1.0 / frequency_s, 2),
        'PointsPerLap': len(interp),
        'MeanSampleSpacing_m': round(distance_mean_m, 2),
        'PointsIn1.5sBrakingWindow': points_in_braking,
    }, interp

