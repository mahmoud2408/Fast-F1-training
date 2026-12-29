# Draw maps of geometric difficulty and numbered corners.
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

COLOR_DIFFICULTY = {'Low': "#2ca02c", 'Medium': "#ff9f1c", 'High': "#d62728"}


def _palette_difficulty():
    """Build a sequential violet palette for the track difficulty maps."""
    base = plt.get_cmap("RdPu")
    return LinearSegmentedColormap.from_list('track_difficulty', base(np.linspace(0.25, 1.0, 256)))


def plot_corner_radius_vs_speed(summary, output_dir, r=None):
    """Plot each corner's minimum curvature radius against its average observed minimum
    speed and report their correlation.
    """
    data = summary.dropna(subset=['MinRadius_m', 'MinSpeed_kmh'])
    if data.empty:
        print('Warning: insufficient data for the radius and speed plot.')
        return

    if r is None and len(data) >= 2:
        r = data['MinRadius_m'].corr(data['MinSpeed_kmh'])

    fig, ax = plt.subplots(figsize=(8, 6))
    for difficulty, color in COLOR_DIFFICULTY.items():
        subset = data[data['Difficulty'] == difficulty]
        ax.scatter(
            subset['MinRadius_m'], subset['MinSpeed_kmh'],
            s=110, color=color, edgecolors="black", label=difficulty, zorder=3,
        )

    for _, row in data.iterrows():
        ax.annotate(
            str(int(row['CornerNumber'])), (row['MinRadius_m'], row['MinSpeed_kmh']),
            textcoords="offset points", xytext=(6, 6), fontsize=9,
        )

    if r is not None:
        ax.set_title(f"Corner radius vs observed minimum speed (r = {r:.2f}, averaged across all laps)")
    else:
        ax.set_title('Corner radius vs observed minimum speed, averaged across laps')

    ax.set_xlabel('Minimum curvature radius (m)')
    ax.set_ylabel('Observed minimum speed (km/h)')
    ax.grid(alpha=0.3)
    ax.legend(title='Difficulty')
    plt.tight_layout()
    path = os.path.join(output_dir, 'corner_radius_vs_speed.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")


def plot_track_curvature_map(spline_track, output_dir, radius_clip=600.0, filename='track_difficulty_map.png', title=None, title_fontsize=None):
    """Map geometric difficulty from the local curvature radius and save the figure."""
    x = spline_track["X"].values
    y = spline_track["Y"].values
    radius = np.clip(spline_track["Radius_m"].values, 0, radius_clip)
    # Normalize difficulty between 0 for a straight or large radius and 1 for a very tight
    # corner.
    difficulty = 1.0 - (radius / radius_clip)

    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    fig, ax = plt.subplots(figsize=(12, 9))
    # Use a sequential palette with a light tone for straights and a dark tone for tight corners.
    # This gives better separation from the white background and avoids similar brightness for
    # red and green.
    lc = LineCollection(segments, cmap=_palette_difficulty(), linewidths=6)
    lc.set_array(difficulty[:-1])
    ax.add_collection(lc)
    ax.set_xlim(x.min() - 100, x.max() + 100)
    ax.set_ylim(y.min() - 100, y.max() + 100)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        title or "Track difficulty based on curvature radius on the reference driver's fastest lap",
        fontsize=title_fontsize,
    )
    cbar = fig.colorbar(lc, ax=ax, shrink=0.7)
    cbar.set_label('Difficulty (0 = straight, 1 = tight corner)', fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    plt.tight_layout()
    path = os.path.join(output_dir, filename)
    # Save a tightly bounded image so long titles fit without clipping.
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 {path}")


def plot_numbered_corner_map(spline_track, corners, output_dir, names=None):
    """Show detected apex locations, numbered corners, and their difficulty levels on the
    track.
    """
    x = spline_track["X"].values
    y = spline_track["Y"].values
    names = names or {}

    fig, ax = plt.subplots(figsize=(13, 11))
    ax.plot(x, y, color="black", linewidth=2, zorder=1)
    ax.set_xlim(x.min() - 350, x.max() + 350)
    ax.set_ylim(y.min() - 350, y.max() + 500)

    x_centre, y_centre = x.mean(), y.mean()
    names_placed = set()

    for corner in corners:
        color = COLOR_DIFFICULTY.get(corner['Difficulty'], "gray")
        ax.scatter(
            corner["X_apex"], corner["Y_apex"], s=220, color=color,
            edgecolors="black", zorder=3,
        )
        ax.annotate(
            str(corner['CornerNumber']), (corner["X_apex"], corner["Y_apex"]),
            ha="center", va="center", fontsize=8, fontweight="bold",
            color="white", zorder=4,
        )

        name = names.get(corner['CornerNumber'])
        if name and name not in names_placed:
            names_placed.add(name)
            dx, dy = corner["X_apex"] - x_centre, corner["Y_apex"] - y_centre
            norm = np.hypot(dx, dy) or 1.0
            offset = 320.0
            xt = corner["X_apex"] + dx / norm * offset
            yt = corner["Y_apex"] + dy / norm * offset
            ax.annotate(
                name,
                (corner["X_apex"], corner["Y_apex"]),
                xytext=(xt, yt),
                ha="center", va="center", fontsize=15, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.8),
                zorder=2,
            )

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=12, label=d)
        for d, c in COLOR_DIFFICULTY.items()
    ]
    ax.legend(handles=handles, title='Difficulty', loc="lower right")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Detected corners and their difficulty on the reference driver's fastest lap", fontsize=18)
    plt.tight_layout()
    path = os.path.join(output_dir, 'numbered_corner_map.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 {path}")
