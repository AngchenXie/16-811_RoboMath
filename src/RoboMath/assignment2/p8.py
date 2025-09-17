#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Problem 8 – Unicycle path interpolation around a fire ring.

- Input reference paths: paths.txt
  Each path has two lines:
    x0 x1 ... x49
    y0 y1 ... y49
  Then the next path (two lines), etc.

- Build a new path p(t) = α_i p^(i)(t) + α_j p^(j)(t) + α_k p^(k)(t),
  with fixed barycentric weights (α_i, α_j, α_k) chosen so that p(0) equals
  the requested start and lies inside the triangle formed by the three chosen
  reference starts. All three reference paths must bypass the fire ring on
  the same side (left or right).

- Interpolation: piecewise-linear between the 50 discrete samples.

- Safety: at all times, distance to ring center (5,5) must be ≥ 1.5.
"""

import argparse
import math
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

RING_CENTER = np.array([5.0, 5.0], dtype=float)
RING_RADIUS = 1.5


# -----------------------------
# IO: read paths.txt
# -----------------------------
def read_paths_txt(path: str) -> List[np.ndarray]:
    """Read reference paths from paths.txt.

    Returns a list of arrays with shape (50, 2).
    """
    paths: List[np.ndarray] = []
    xs, ys = [], []
    with open(path, "r") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            vals = [float(v) for v in line.split()]
            if len(xs) == 0:
                # we don't know whether this is x or y yet; we collect two lines per path
                xs = vals
            else:
                ys = vals
                if len(xs) != len(ys):
                    raise ValueError("Mismatched x/y length in paths.txt")
                if len(xs) != 50:
                    raise ValueError("Each path must have 50 points")
                arr = np.stack(
                    [np.array(xs, dtype=float), np.array(ys, dtype=float)], axis=1
                )
                paths.append(arr)
                xs, ys = [], []
    if xs or ys:
        raise ValueError("Unfinished path at file end (need pairs of lines)")
    return paths


# -----------------------------
# Geometry helpers
# -----------------------------
def triangle_barycentric(
    P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray
) -> np.ndarray:
    """Compute barycentric coordinates (α, β, γ) of point P with respect to triangle
    ABC.

    Returns (α, β, γ) such that P = αA + βB + γC and α+β+γ = 1.
    """
    M = np.array([[A[0], B[0], C[0]], [A[1], B[1], C[1]], [1.0, 1.0, 1.0]], dtype=float)
    rhs = np.array([P[0], P[1], 1.0], dtype=float)
    try:
        w = np.linalg.solve(M, rhs)  # (α, β, γ)
    except np.linalg.LinAlgError:
        # Degenerate triangle (collinear)
        w = np.array([np.nan, np.nan, np.nan])
    return w


def inside_triangle_nonneg(bary: np.ndarray, tol: float = 1e-12) -> bool:
    """Check α,β,γ ≥ 0 and sum ~= 1 (numerically)."""
    if np.any(~np.isfinite(bary)):
        return False
    return (bary.min() >= -tol) and (abs(np.sum(bary) - 1.0) <= 1e-9)


def path_side(path: np.ndarray) -> str:
    """Heuristic 'side' of bypass relative to ring center:

    Find the point of the path closest to the center; if that point's x < center_x, call
    it 'left', else 'right'.
    """
    diffs = path - RING_CENTER
    dists2 = np.einsum("ij,ij->i", diffs, diffs)
    idx = int(np.argmin(dists2))
    return "left" if path[idx, 0] < RING_CENTER[0] else "right"


def piecewise_linear_eval(samples: np.ndarray, t: float) -> np.ndarray:
    """Evaluate a path given discrete samples (N,2) at continuous t in [0,1] using
    piecewise linear interpolation.

    samples: shape (N,2), with N=50 here.
    """
    N = samples.shape[0]
    s = t * (N - 1)
    i = int(math.floor(s))
    if i >= N - 1:
        return samples[-1].copy()
    frac = s - i
    return (1.0 - frac) * samples[i] + frac * samples[i + 1]


def combine_paths_linear(
    pths: List[np.ndarray], weights: np.ndarray, t: float
) -> np.ndarray:
    """Weighted sum of three reference paths evaluated at time t in [0,1]."""
    assert len(pths) == 3 and len(weights) == 3
    pts = [piecewise_linear_eval(pths[k], t) for k in range(3)]
    return weights[0] * pts[0] + weights[1] * pts[1] + weights[2] * pts[2]


def safe_from_ring(pt: np.ndarray, eps: float = 0.0) -> bool:
    """Check distance from ring center >= radius + eps."""
    return np.linalg.norm(pt - RING_CENTER) >= (RING_RADIUS + eps)


# -----------------------------
# Selection of 3 reference paths
# -----------------------------
def select_three_paths(
    paths: List[np.ndarray], start_xy: np.ndarray
) -> Tuple[List[np.ndarray], np.ndarray, List[int], str]:
    """Pick three paths on the same side whose start-point triangle contains start_xy.

    Returns (chosen_paths, bary_weights, indices, side).
    Strategy: try all triplets whose 'side' matches and whose start triangle contains the start;
    prefer triplets with smaller average distance of starts to start_xy.
    """
    m = len(paths)
    starts = np.array([p[0] for p in paths])  # (m,2)
    sides = [path_side(p) for p in paths]
    # Precompute distances to start
    dists = np.linalg.norm(starts - start_xy[None, :], axis=1)

    best = None  # (score, [i,j,k], bary)
    for i in range(m):
        for j in range(i + 1, m):
            if sides[i] != sides[j]:
                continue
            for k in range(j + 1, m):
                if sides[i] != sides[k]:
                    continue
                A, B, C = starts[i], starts[j], starts[k]
                bary = triangle_barycentric(start_xy, A, B, C)
                if not inside_triangle_nonneg(bary):
                    continue
                score = (dists[i] + dists[j] + dists[k]) / 3.0
                if (best is None) or (score < best[0]):
                    best = (score, [i, j, k], bary)
    if best is None:
        raise RuntimeError(
            "Could not find three same-side paths whose start triangle contains the given start."
        )
    _, idxs, bary = best
    chosen = [paths[idxs[0]], paths[idxs[1]], paths[idxs[2]]]
    return chosen, bary, idxs, sides[idxs[0]]


# -----------------------------
# Build interpolated path and check safety
# -----------------------------
def build_path(
    paths3: List[np.ndarray], weights: np.ndarray, num_samples: int = 1000
) -> np.ndarray:
    """Build a dense sampled path p(t) (num_samples x 2) using piecewise-linear
    interpolation and fixed weights."""
    ts = np.linspace(0.0, 1.0, num_samples)
    out = np.zeros((num_samples, 2), dtype=float)
    for m, t in enumerate(ts):
        out[m] = combine_paths_linear(paths3, weights, t)
    return out


def check_fire_safety(path_dense: np.ndarray, margin: float = 0.0) -> bool:
    """Ensure all points are outside the ring.

    margin >= 0 can add a safety buffer.
    """
    radii = np.linalg.norm(path_dense - RING_CENTER[None, :], axis=1)
    return np.all(radii >= RING_RADIUS + margin)


# -----------------------------
# Plotting
# -----------------------------
def plot_result(
    paths3: List[np.ndarray],
    weights: np.ndarray,
    interpolated: np.ndarray,
    start_xy: np.ndarray,
    side: str,
    out_path: Optional[str],
):
    fig, ax = plt.subplots(figsize=(6, 6))
    # Fire ring
    th = np.linspace(0, 2 * math.pi, 400)
    ring_x = RING_CENTER[0] + RING_RADIUS * np.cos(th)
    ring_y = RING_CENTER[1] + RING_RADIUS * np.sin(th)
    ax.plot(ring_x, ring_y, "k--", lw=1.5, label="Fire ring (r=1.5)")

    # Reference paths
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]
    for k, pth in enumerate(paths3):
        ax.plot(
            pth[:, 0],
            pth[:, 1],
            color=colors[k],
            lw=1.8,
            alpha=0.8,
            label=f"ref path {k+1}",
        )

    # Interpolated path
    ax.plot(
        interpolated[:, 0], interpolated[:, 1], "r", lw=2.2, label="interpolated path"
    )

    # Start & goal
    ax.scatter([start_xy[0]], [start_xy[1]], c="m", s=40, zorder=5, label="start")
    ax.scatter([8.0], [8.0], c="black", s=40, zorder=5, label="goal (8,8)")

    ax.set_aspect("equal", "box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Unicycle path interpolation (side: {side})")
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=180)
        print(f"Saved figure to: {out_path}")
    else:
        plt.show()


# -----------------------------
# CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Problem 8: Unicycle path interpolation"
    )
    parser.add_argument("--paths", type=str, required=True, help="path to paths.txt")
    parser.add_argument(
        "--start",
        type=float,
        nargs=2,
        required=True,
        metavar=("X0", "Y0"),
        help="start position (x0 y0)",
    )
    parser.add_argument(
        "--out", type=str, default=None, help="output figure path (e.g., figure.png)"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1000,
        help="number of dense samples along the path",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.0,
        help="extra safety margin beyond ring radius",
    )
    args = parser.parse_args()

    # Read reference paths
    paths = read_paths_txt(args.paths)
    print(f"Loaded {len(paths)} reference paths from {args.paths}")

    start_xy = np.array(args.start, dtype=float)

    # Select 3 paths and weights (barycentric)
    paths3, weights, idxs, side = select_three_paths(paths, start_xy)
    print(f"Selected reference path indices (0-based): {idxs}, side={side}")
    print(f"Barycentric weights = {weights} (sum={weights.sum():.6f})")

    # Build interpolated path
    interp = build_path(paths3, weights, num_samples=args.samples)

    # Safety check
    ok = check_fire_safety(interp, margin=args.margin)
    print(f"Safety check (outside ring with margin={args.margin}): {ok}")
    if not ok:
        print(
            "WARNING: Interpolated path approaches or intersects the fire ring. "
            "Consider choosing different reference paths or increasing margin."
        )

    # Plot
    plot_result(paths3, weights, interp, start_xy, side, args.out)


if __name__ == "__main__":
    main()
