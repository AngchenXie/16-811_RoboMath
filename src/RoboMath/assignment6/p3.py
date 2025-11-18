"""
16-811 Math Fundamentals for Robotics, Fall 2025
Assignment 6 - Problem 3:
Shortest-path motion planning for a convex polygon robot in 2D
(translations only, no rotations).

This script:
  • Builds configuration-space obstacles via Minkowski sum.
  • Computes a shortest path for the robot's reference point using a
    visibility graph and Dijkstra's algorithm.
  • Visualizes 4 scenarios and saves PNG figures:
        - Triangle robot (path exists)
        - Square robot (path exists)
        - Hexagon robot (path exists)
        - Failure case (no path)
"""

from __future__ import annotations
import math
from math import hypot
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import heapq

Point = Tuple[float, float]
Polygon = List[Point]


# ============================================================
# Basic geometry helpers
# ============================================================

def cross(o: Point, a: Point, b: Point) -> float:
    """2D cross product (OA x OB)."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull(points: List[Point]) -> Polygon:
    """Convex hull using Andrew's monotone chain."""
    pts = sorted(set(points))
    if len(pts) <= 1:
        return pts

    lower, upper = [], []

    # Build lower hull
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    # Upper hull
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def segment_intersection(a: Point, b: Point, c: Point, d: Point) -> bool:
    """Check intersection between two segments (including touching)."""

    def orient(o, x, y):
        v = cross(o, x, y)
        if v > 1e-9:
            return 1
        if v < -1e-9:
            return -1
        return 0

    def on_segment(p, q, r):
        """Check if q is on segment pr."""
        return (min(p[0], r[0]) - 1e-9 <= q[0] <= max(p[0], r[0]) + 1e-9 and
                min(p[1], r[1]) - 1e-9 <= q[1] <= max(p[1], r[1]) + 1e-9 and
                abs(cross(p, r, q)) <= 1e-9)

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and on_segment(a, c, b):
        return True
    if o2 == 0 and on_segment(a, d, b):
        return True
    if o3 == 0 and on_segment(c, a, d):
        return True
    if o4 == 0 and on_segment(c, b, d):
        return True

    return False


def point_in_polygon(pt: Point, poly: Polygon) -> bool:
    """Ray casting test: True if inside or on boundary."""
    x, y = pt
    inside = False
    n = len(poly)

    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]

        # On boundary
        if abs(cross(poly[i], poly[(i + 1) % n], pt)) <= 1e-9 and \
           min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 and \
           min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9:
            return True

        # Ray cast
        if (y1 > y) != (y2 > y):
            t = (y - y1) / (y2 - y1 + 1e-12)
            xx = x1 + t * (x2 - x1)
            if xx >= x:
                inside = not inside

    return inside


def line_of_sight(p: Point, q: Point, obstacles: List[Polygon]) -> bool:
    """Return True if segment pq does NOT pass through obstacle interior."""
    for poly in obstacles:
        mid = ((p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5)
        if point_in_polygon(mid, poly):
            return False

        n = len(poly)
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            if p == a or p == b or q == a or q == b:
                continue
            if segment_intersection(p, q, a, b):
                return False
    return True


# ============================================================
# Visibility graph + Dijkstra (point robot)
# ============================================================

def build_visibility_graph(obstacles: List[Polygon], start: Point, goal: Point):
    """Build visibility graph over start, goal, and all obstacle vertices."""
    nodes = [start, goal]
    for poly in obstacles:
        nodes.extend(poly)

    # Unique nodes
    unique = []
    for p in nodes:
        if p not in unique:
            unique.append(p)
    nodes = unique

    edges = {p: [] for p in nodes}
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            p, q = nodes[i], nodes[j]
            if line_of_sight(p, q, obstacles):
                d = hypot(p[0] - q[0], p[1] - q[1])
                edges[p].append((q, d))
                edges[q].append((p, d))
    return nodes, edges


def dijkstra(nodes, edges, start, goal):
    """Dijkstra on visibility graph."""
    INF = 1e18
    dist = {p: INF for p in nodes}
    prev = {}
    dist[start] = 0.0
    pq = [(0.0, start)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u] + 1e-9:
            continue
        if u == goal:
            break
        for v, w in edges[u]:
            nd = d + w
            if nd < dist[v] - 1e-9:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))

    if dist[goal] >= INF:
        return None

    path = []
    cur = goal
    while True:
        path.append(cur)
        if cur == start:
            break
        cur = prev[cur]
    path.reverse()
    return path


def shortest_path_point_robot(obstacles: List[Polygon], start: Point, goal: Point):
    nodes, edges = build_visibility_graph(obstacles, start, goal)
    return dijkstra(nodes, edges, start, goal)


# ============================================================
# Minkowski sum + C-space obstacles
# ============================================================

def minkowski_expand_obstacle(obstacle: Polygon, robot: Polygon) -> Polygon:
    """Obstacle ⊕ (−robot)."""
    pts = []
    for ox, oy in obstacle:
        for rx, ry in robot:
            pts.append((ox - rx, oy - ry))
    return convex_hull(pts)


def shortest_path_polygon_robot(robot, obstacles, start, goal):
    """Plan shortest path using configuration space."""
    grown = [minkowski_expand_obstacle(obs, robot) for obs in obstacles]

    # Start/goal collision check
    for g in grown:
        if point_in_polygon(start, g) or point_in_polygon(goal, g):
            return None, grown

    path = shortest_path_point_robot(grown, start, goal)
    return path, grown


# ============================================================
# Visualization
# ============================================================

def translate_polygon(poly, offset):
    dx, dy = offset
    return [(x + dx, y + dy) for x, y in poly]


def plot_robot_env(robot, obstacles, start, goal, filename, title, expect_path=True):
    """Plan & visualize one scenario, including failure case."""
    print(f"[INFO] Generating: {filename}")

    path, grown = shortest_path_polygon_robot(robot, obstacles, start, goal)

    fig, ax = plt.subplots(figsize=(6, 6))

    # ---- 1. Draw original workspace obstacles ----
    for poly in obstacles:
        ax.add_patch(MplPolygon(poly, closed=True,
                                facecolor="0.8", edgecolor="0.3"))

    # ---- 2. Draw grown (C-space) obstacles ----
    for poly in grown:
        ax.add_patch(MplPolygon(poly, closed=True,
                                fill=False, linestyle="--",
                                edgecolor="0.5", linewidth=1.2))

    # ---- 3. If path exists, draw visibility graph edges ----
    if path is not None:
        nodes, edges = build_visibility_graph(grown, start, goal)
        for u in nodes:
            for v, _ in edges[u]:
                if u < v:
                    ax.plot([u[0], v[0]], [u[1], v[1]],
                            linestyle=":", linewidth=0.6, color="0.6")

    # ---- 4. Draw shortest path for reference point ----
    if path is not None:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, color="blue", linewidth=2.2, label="Shortest path")
    else:
        ax.text(0.5, 0.95, "No valid path found",
                transform=ax.transAxes, color="red",
                ha="center", va="top", fontsize=11)

    # ---- 5. Draw robot at start, goal, and mid (if path exists) ----
    start_robot = translate_polygon(robot, start)
    goal_robot = translate_polygon(robot, goal)
    ax.add_patch(MplPolygon(start_robot, closed=True,
                            facecolor="green", alpha=0.7,
                            edgecolor="black", label="Robot (start)"))
    ax.add_patch(MplPolygon(goal_robot, closed=True,
                            facecolor="red", alpha=0.7,
                            edgecolor="black", label="Robot (goal)"))

    if path is not None and len(path) > 2:
        mid = path[len(path)//2]
        mid_robot = translate_polygon(robot, mid)
        ax.add_patch(MplPolygon(mid_robot, closed=True,
                                facecolor="orange", alpha=0.7,
                                edgecolor="black", label="Robot (mid)"))

    # ---- 6. FIX: Force consistent axes for all scenarios ----
    ax.set_xlim(-1, 11)
    ax.set_ylim(-1, 11)

    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, linestyle=":", linewidth=0.4)

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()

    print(f"[INFO] Saved: {filename}")


# ============================================================
# Scenarios
# ============================================================

def triangle_robot_scenario():
    robot = [(-0.3, -0.3), (0.3, -0.3), (0.0, 0.4)]

    obstacles = [
        [(2, 4), (3.2, 4.2), (3.0, 5.4), (1.8, 5.2)],
        [(4, 3), (5.2, 3.2), (5.0, 4.4), (3.8, 4.2)],
        [(6, 3.5), (7.2, 3.7), (7.0, 4.9), (5.8, 4.7)],
        [(3, 6), (4.2, 6.2), (4.0, 7.4), (2.8, 7.2)],
        [(5, 6.5), (6.2, 6.7), (6.0, 7.9), (4.8, 7.7)],
    ]

    start = (0.7, 0.7)
    goal = (9.1, 8.6)

    plot_robot_env(
        robot, obstacles, start, goal,
        filename="hw6_q3_triangle_robot.png",
        title="Shortest Path for Triangle Robot in Polygonal Environment",
        expect_path=True
    )


def square_robot_scenario():
    robot = [(-0.45, -0.45), (0.45, -0.45), (0.45, 0.45), (-0.45, 0.45)]

    obstacles = [
        [(2, 4), (3.4, 4.1), (3.2, 5.3), (1.8, 5.2)],
        [(4.5, 3), (5.9, 3.1), (5.7, 4.3), (4.3, 4.2)],
        [(6.5, 4.2), (7.9, 4.3), (7.7, 5.5), (6.3, 5.4)],
        [(2.3, 6.5), (3.7, 6.6), (3.5, 7.8), (2.1, 7.7)],
    ]

    start = (0.7, 0.7)
    goal = (9.1, 8.6)

    plot_robot_env(
        robot, obstacles, start, goal,
        filename="hw6_q3_square_robot.png",
        title="Shortest Path for Square Robot in Polygonal Environment",
        expect_path=True
    )


def hexagon_robot_scenario():
    radius = 0.5
    robot = [(radius * math.cos(i * math.pi / 3.0),
              radius * math.sin(i * math.pi / 3.0)) for i in range(6)]

    obstacles = [
        [(1.8, 3.8), (3.0, 4.0), (2.8, 5.2), (1.6, 5.0)],
        [(3.8, 2.0), (5.0, 2.2), (4.8, 3.4), (3.6, 3.2)],
        [(6.0, 2.5), (7.2, 2.7), (7.0, 3.9), (5.8, 3.7)],
        [(2.5, 6.2), (3.7, 6.4), (3.5, 7.6), (2.3, 7.4)],
    ]

    start = (0.7, 0.7)
    goal = (9.1, 8.6)

    plot_robot_env(
        robot, obstacles, start, goal,
        filename="hw6_q3_hexagon_robot.png",
        title="Shortest Path for Hexagon Robot in Polygonal Environment",
        expect_path=True
    )


def failure_scenario():
    """
    Failure case:
        The start configuration lies inside a grown (C-space) obstacle,
        so no valid path exists.
    """
    print("\n[INFO] Running failure scenario...")

    radius = 0.5
    robot = [(radius * math.cos(i * math.pi / 3.0),
              radius * math.sin(i * math.pi / 3.0)) for i in range(6)]

    # Same obstacles as hexagon case
    obstacles = [
        [(1.8, 3.8), (3.0, 4.0), (2.8, 5.2), (1.6, 5.0)],
        [(3.8, 2.0), (5.0, 2.2), (4.8, 3.4), (3.6, 3.2)],
        [(6.0, 2.5), (7.2, 2.7), (7.0, 3.9), (5.8, 3.7)],
        [(2.5, 6.2), (3.7, 6.4), (3.5, 7.6), (2.3, 7.4)],
    ]

    # Start is intentionally inside C-space obstacle
    start = (2.9, 4.6)
    goal = (9.1, 8.6)

    filename = "hw6_q3_failure_case.png"
    print(f"[INFO] Failure scenario saving to: {filename}")

    plot_robot_env(
        robot, obstacles, start, goal,
        filename=filename,
        title="Failure Case: No Path (Invalid Start Configuration)",
        expect_path=False
    )

    print("[INFO] Failure scenario completed.\n")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    triangle_robot_scenario()
    square_robot_scenario()
    hexagon_robot_scenario()
    failure_scenario()

    print("Generated 4 figures for Problem 3:")
    print("  hw6_q3_triangle_robot.png")
    print("  hw6_q3_square_robot.png")
    print("  hw6_q3_hexagon_robot.png")
    print("  hw6_q3_failure_case.png")