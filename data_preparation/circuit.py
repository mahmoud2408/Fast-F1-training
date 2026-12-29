# Estimate circuit length from lap telemetry.
def estimate_track_length(session):
    """Estimate track length from the maximum accumulated distance on the fastest valid
    lap. The result depends on the racing line and telemetry resolution and serves as a
    reference for the analysis.
    """
    quicklaps = session.laps.pick_quicklaps()
    if quicklaps.empty:
        raise ValueError('There are no quicklapsums available in the session to estimate the length of the circuit.')

    lap = quicklaps.pick_fastest()
    tel = lap.get_telemetry()
    return float(tel["Distance"].max())
