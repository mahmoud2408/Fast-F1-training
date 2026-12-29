# Extract and clean lap timing data.
def clean_laps(session, year=None, gp=None, session_type=None):
    laps=session.laps.copy()
    keep_cols = [
        "Driver", "Team", "TeamName",  # Retain the timing columns available from FastF1.
        "LapNumber", "LapTime",
        "Sector1Time", "Sector2Time", "Sector3Time",
        "Compound", "TyreLife", "FreshTyre",
        "PitInTime", "PitOutTime"
    ]
    existing = [c for c in keep_cols if c in laps.columns]
    laps = laps[existing].copy()

    # Store session identifiers for traceability.
    if year is not None: laps["Year"] = year
    if gp is not None: laps["GrandPrix"] = gp
    if session_type is not None: laps["Session"] = session_type

    # Remove pit laps.
    if "PitInTime" in laps.columns and "PitOutTime" in laps.columns:
        laps = laps[laps["PitInTime"].isna() & laps["PitOutTime"].isna()].copy()

    # Remove laps without a recorded lap time.
    laps = laps.dropna(subset=["LapTime"]).copy()

    # Convert lap times to seconds.
    laps["LapTime_s"] = laps["LapTime"].dt.total_seconds()

    # Remove the slowest one percent of lap times.
    q99 = laps["LapTime_s"].quantile(0.99)
    laps = laps[laps["LapTime_s"] <= q99].copy()

    return laps
