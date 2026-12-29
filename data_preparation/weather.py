# Extract and clean session weather data.
def clean_conditions(w):
    """Clean weather readings and sort them by time. Air and track temperature are required
    for a valid observation.
    """
    w = w.dropna(how="all").copy()
    w = w.drop_duplicates().copy()

    critical_cols = [c for c in ["AirTemp", "TrackTemp"] if c in w.columns]
    if critical_cols:
        w = w.dropna(subset=critical_cols).copy()

    if "Time" in w.columns:
        w = w.sort_values("Time").reset_index(drop=True)

    return w

# Copy the weather observations from the selected FastF1 session.
def extract_conditions(session, year, gp, session_type):
    w = session.weather_data.copy()
    w["Year"] = year
    w["GrandPrix"] = gp
    w["Session"] = session_type
    return w
