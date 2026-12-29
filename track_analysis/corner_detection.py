# Detect corner intervals from the local radius of curvature.
import numpy as np

RADIUS_THRESHOLD_CORNER_M = 300.0


def detect_corners(spline_track, radius_threshold=RADIUS_THRESHOLD_CORNER_M):
    """Find contiguous track intervals where the curvature radius falls below the
    threshold. Wrap intervals at the lap boundary and return the minimum radius, apex,
    and distance limits for each corner.
    """
    is_corner = (spline_track["Radius_m"] < radius_threshold).values
    n = len(is_corner)

    # Rotate the origin to a straight so a corner crossing the lap boundary stays in one
    # interval.
    idx_straight = np.where(~is_corner)[0]
    offset = int(idx_straight[0]) if len(idx_straight) > 0 else 0
    is_corner_rot = np.roll(is_corner, -offset)

    corners = []
    i = 0
    while i < n:
        if is_corner_rot[i]:
            start = i
            while i < n and is_corner_rot[i]:
                i += 1
            end = i - 1
            idx_original = (np.arange(start, end + 1) + offset) % n
            segment = spline_track.iloc[idx_original]
            apex_idx = segment["Radius_m"].idxmin()
            corners.append(
                {
                    "Apex_idx": apex_idx,
                    'MinRadius_m': float(segment["Radius_m"].min()),
                    "s_apex_m": float(spline_track.loc[apex_idx, "s"]),
                    "X_apex": float(spline_track.loc[apex_idx, "X"]),
                    "Y_apex": float(spline_track.loc[apex_idx, "Y"]),
                    # Keep each corner's distance interval for joining with telemetry.
                    's_start_m': float(segment["s"].iloc[0]),
                    's_end_m': float(segment["s"].iloc[-1]),
                }
            )
        else:
            i += 1

    corners_sorted = sorted(corners, key=lambda c: c["s_apex_m"])
    for number, corner in enumerate(corners_sorted, start=1):
        corner['CornerNumber'] = number

    return corners_sorted


def classify_difficulty(corners):
    """Classify corners as Low, Medium, or High difficulty using terciles of minimum
    curvature radius within the session.
    """
    if not corners:
        return corners
    radii = np.array([c['MinRadius_m'] for c in corners])
    p33, p66 = np.percentile(radii, [33, 66])
    for c in corners:
        if c['MinRadius_m'] <= p33:
            c['Difficulty'] = 'High'
        elif c['MinRadius_m'] <= p66:
            c['Difficulty'] = 'Medium'
        else:
            c['Difficulty'] = 'Low'
    return corners
