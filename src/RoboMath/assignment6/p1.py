"""
16-811 Math Fundamentals for Robotics, Fall 2025
Assignment 6 - Problem 1: 2D Convex Hull

This file implements a 2D convex hull algorithm (Andrew's monotone chain).
Input:  a finite set of 2D points
Output: a polygon (list of vertices in CCW order) that is the boundary of the
        minimal convex set containing all input points.

No built-in convex hull routines are used.
"""

from __future__ import annotations
import random
from typing import List, Tuple

import matplotlib.pyplot as plt

Point = Tuple[float, float]


def cross(o: Point, a: Point, b: Point) -> float:
    """
    2D cross product of OA and OB vectors, i.e. z-component of (a - o) x (b - o).
    >0: OAB makes a counter-clockwise turn
    <0: clockwise
    =0: collinear
    """
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull(points: List[Point]) -> List[Point]:
    """
    Compute the convex hull of a set of 2D points using Andrew's monotone chain algorithm.

    Args:
        points: list of (x, y) pairs.

    Returns:
        hull: list of vertices of the convex hull in counter-clockwise order,
              without repeating the first vertex at the end.
    """
    # Remove duplicates and sort by x, then by y
    pts = sorted(set(points))
    n = len(pts)

    if n <= 1:
        return pts

    # Build lower hull
    lower: List[Point] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            # Pop last point while we turn clockwise or are collinear
            lower.pop()
        lower.append(p)

    # Build upper hull
    upper: List[Point] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    # Concatenate lower and upper to get full hull
    # Last point of each list is omitted because it is repeated at the beginning of the other list.
    hull = lower[:-1] + upper[:-1]
    return hull


def plot_points_and_hull(points: List[Point],
                         hull: List[Point],
                         title: str,
                         filename: str | None = None) -> None:
    """
    Plot the input points and the convex hull polygon.

    Args:
        points: list of input points.
        hull: list of hull vertices in CCW order.
        title: plot title.
        filename: if given, save the figure as this filename.
    """
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    plt.figure()
    # Plot all input points
    plt.scatter(xs, ys, s=10)

    if len(hull) > 0:
        # Close the hull by repeating the first vertex at the end
        hx = [p[0] for p in hull] + [hull[0][0]]
        hy = [p[1] for p in hull] + [hull[0][1]]
        plt.plot(hx, hy, linewidth=2)

    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis("equal")
    plt.grid(True)

    if filename is not None:
        plt.savefig(filename, dpi=150, bbox_inches="tight")
    # If you want to view interactively, uncomment:
    # plt.show()

    plt.close()


def generate_random_points(num_points: int,
                           x_range=(-1.0, 1.0),
                           y_range=(-1.0, 1.0)) -> List[Point]:
    """Generate a list of random 2D points uniformly in a rectangle."""
    xs = [random.uniform(*x_range) for _ in range(num_points)]
    ys = [random.uniform(*y_range) for _ in range(num_points)]
    return list(zip(xs, ys))


def demo_small_examples():
    """A few small examples with just a handful of points."""
    # Example 1: simple square with an interior point
    points1 = [(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)]
    hull1 = convex_hull(points1)
    plot_points_and_hull(points1, hull1,
                         title="Convex Hull - Small Example 1",
                         filename="hw6_q1_small_example1.png")

    # Example 2: random points (e.g., 10 points)
    points2 = generate_random_points(10, x_range=(0, 2), y_range=(0, 2))
    hull2 = convex_hull(points2)
    plot_points_and_hull(points2, hull2,
                         title="Convex Hull - Small Example 2 (10 points)",
                         filename="hw6_q1_small_example2.png")


def demo_large_examples():
    """Examples with many points, including more than 1000 points."""
    # Medium example: 100 points
    points_med = generate_random_points(100, x_range=(-2, 2), y_range=(-2, 2))
    hull_med = convex_hull(points_med)
    plot_points_and_hull(points_med, hull_med,
                         title="Convex Hull - Medium Example (100 points)",
                         filename="hw6_q1_medium_100.png")

    # Large example: 1000+ points
    points_large = generate_random_points(1500, x_range=(-5, 5), y_range=(-5, 5))
    hull_large = convex_hull(points_large)
    plot_points_and_hull(points_large, hull_large,
                         title="Convex Hull - Large Example (1500 points)",
                         filename="hw6_q1_large_1500.png")


def main():
    random.seed(0)  # for reproducibility
    demo_small_examples()
    demo_large_examples()
    print("Generated convex hull examples and saved figures to PNG files.")


if __name__ == "__main__":
    main()