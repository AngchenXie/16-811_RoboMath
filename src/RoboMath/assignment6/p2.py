"""
Generates multiple diverse test environments for Problem 2
(Shortest Path in 2D Polygonal Environments).

Requires: the geometry, visibility graph, and Dijkstra functions
from hw6_q2_shortest_path.py (included below for completeness).
"""

from __future__ import annotations
import math
import matplotlib.pyplot as plt
import heapq
from typing import List, Tuple, Optional
import random

Point = Tuple[float, float]
Polygon = List[Point]

# =============================================================
# Geometry utilities (same as previous code)
# =============================================================
def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])

def ccw(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

def segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    o1 = ccw(a, b, c)
    o2 = ccw(a, b, d)
    o3 = ccw(c, d, a)
    o4 = ccw(c, d, b)
    return o1 * o2 < 0 and o3 * o4 < 0

def on_segment(a: Point, b: Point, p: Point) -> bool:
    return (min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and
            min(a[1], b[1]) <= p[1] <= max(a[1], b[1]) and
            abs(ccw(a, b, p)) < 1e-9)

def point_in_polygon(pt: Point, poly: Polygon) -> bool:
    x, y = pt
    cnt = 0
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i+1) % n]
        if on_segment(a, b, pt):
            return True
        if (a[1] > y) != (b[1] > y):
            t = (y - a[1]) / (b[1] - a[1])
            x_int = a[0] + t * (b[0] - a[0])
            if x_int > x:
                cnt += 1
    return (cnt % 2) == 1

def segment_intersects_polygon(p: Point, q: Point, poly: Polygon) -> bool:
    # Check mid-point inside polygon → interior crossing
    mid = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
    if point_in_polygon(mid, poly):
        return True

    # Check proper intersection with edges
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i+1) % n]
        if segments_intersect(p, q, a, b):
            return True
    return False

def visible(p: Point, q: Point, polygons: List[Polygon]) -> bool:
    for poly in polygons:
        if segment_intersects_polygon(p, q, poly):
            return False
    return True

# =============================================================
# Visibility Graph + Dijkstra
# =============================================================
def build_visibility_graph(start, goal, polygons):
    nodes = [start, goal]
    for poly in polygons:
        nodes.extend(poly)
    graph = {p: [] for p in nodes}

    N = len(nodes)
    for i in range(N):
        for j in range(i+1, N):
            p, q = nodes[i], nodes[j]
            if visible(p, q, polygons):
                d = dist(p, q)
                graph[p].append((q, d))
                graph[q].append((p, d))
    return graph

def dijkstra(graph, start, goal):
    pq = [(0, start)]
    visited = set()
    parent = {start: None}
    dist_map = {start: 0}

    while pq:
        d, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        if u == goal:
            break
        for v, w in graph[u]:
            nd = d + w
            if v not in dist_map or nd < dist_map[v]:
                dist_map[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))

    if goal not in parent:
        return None
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    return list(reversed(path))

# =============================================================
# Plotting
# =============================================================
def plot_env(polygons, start, goal, path, filename, title=None):
    plt.figure(figsize=(6,6))
    for poly in polygons:
        xs = [p[0] for p in poly] + [poly[0][0]]
        ys = [p[1] for p in poly] + [poly[0][1]]
        plt.plot(xs, ys, 'k-', linewidth=1.5)

    plt.scatter([start[0]], [start[1]], c='green', s=80, label='Start')
    plt.scatter([goal[0]], [goal[1]], c='red', s=80, label='Goal')

    if path:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        plt.plot(xs, ys, 'b-', linewidth=2, label='Shortest Path')

    plt.axis('equal')
    plt.grid(True)
    if title:
        plt.title(title)
    plt.legend()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()

# =============================================================
# Test Case Generators
# =============================================================
def case_simple():
    polygons = [
        [(1,1), (3,1), (3,3), (1,3)],
        [(5,0), (6,1), (5,2)],
    ]
    start = (0, 0)
    goal = (7, 1)
    return polygons, start, goal, "case1_simple"

def case_overlap():
    polygons = [
        [(2,1), (4,1), (4,3), (2,3)],
        [(3,2), (5,2), (5,4), (3,4)],  # overlaps previous
        [(6,0), (7,1), (6,2)]
    ]
    start = (0, 2)
    goal = (8, 3)
    return polygons, start, goal, "case2_overlap"

def case_corridor():
    # Narrow corridor shaped obstacles
    polygons = [
        [(2,0), (3,0), (3,4), (2,4)],
        [(5,0), (6,0), (6,4), (5,4)],
    ]
    start = (0,2)
    goal = (8,2)
    return polygons, start, goal, "case3_corridor"

def case_dense():
    # 10 random convex quadrilaterals
    polygons = []
    random.seed(0)
    for _ in range(10):
        cx, cy = random.uniform(1,9), random.uniform(1,9)
        r = random.uniform(0.4, 1.2)
        poly = [
            (cx-r, cy-r),
            (cx+r, cy-r),
            (cx+r, cy+r),
            (cx-r, cy+r)
        ]
        polygons.append(poly)
    start, goal = (0,0), (10,10)
    return polygons, start, goal, "case4_dense"

def case_no_path():
    polygons = [
        [(1,1), (4,1), (4,4), (1,4)]  # giant block around start/goal
    ]
    start = (2,2)   # inside the polygon → no path
    goal = (6,6)
    return polygons, start, goal, "case5_no_path"

# =============================================================
# Main
# =============================================================
def run_case(polygons, start, goal, name):
    graph = build_visibility_graph(start, goal, polygons)
    path = dijkstra(graph, start, goal)

    title = f"Problem 2 – {name.replace('_',' ').title()}"
    plot_env(polygons, start, goal, path,
             f"hw6_q2_{name}.png",
             title=title)

def main():
    cases = [
        case_simple(),
        case_overlap(),
        case_corridor(),
        case_dense(),
        case_no_path(),
    ]
    for polygons, start, goal, name in cases:
        run_case(polygons, start, goal, name)
        print("Generated:", f"hw6_q2_{name}.png")

if __name__ == "__main__":
    main()
    print("All test cases generated.")