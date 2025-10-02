import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ==========================================
# Problem 4(d): Detect four dominant planes in clean_hallway.txt
# ==========================================

# ---------- 1) Load point cloud ----------
data_path = Path("src/RoboMath/assignment3/clean_hallway.txt")
pts_all = np.loadtxt(data_path)   # shape: (N, 3)
assert pts_all.shape[1] == 3
N_total = pts_all.shape[0]
print(f"[Info] Loaded {N_total} points from {data_path}")

# ---------- 2) Helpers ----------
def fit_plane_from_points(p1, p2, p3):
    """Given 3 points, return normalized plane parameters (a,b,c,d) for ax+by+cz+d=0.
       Returns None if the three points are collinear."""
    v1, v2 = p2 - p1, p3 - p1
    normal = np.cross(v1, v2)
    nrm = np.linalg.norm(normal)
    if nrm == 0:
        return None
    a, b, c = normal / nrm
    d = -np.dot([a, b, c], p1)
    return a, b, c, d

def point_to_plane_distance(pts, plane):
    """Orthogonal distances from pts to plane ax+by+cz+d=0."""
    a, b, c, d = plane
    num = np.abs(a*pts[:,0] + b*pts[:,1] + c*pts[:,2] + d)
    den = np.sqrt(a*a + b*b + c*c)
    return num / den

def ransac_plane(pts, num_iters=5000, threshold=0.01, min_inliers=300):
    """RANSAC on a set of points to detect one dominant plane.
       Returns: best_plane (a,b,c,d), inlier_idx (np.array of indices) or (None, empty) if fail."""
    N = pts.shape[0]
    best_plane, best_inliers = None, np.array([], dtype=int)

    if N < 3:
        return None, best_inliers

    rng = np.random.default_rng()
    for _ in range(num_iters):
        idx = rng.choice(N, size=3, replace=False)
        p1, p2, p3 = pts[idx]
        plane = fit_plane_from_points(p1, p2, p3)
        if plane is None:
            continue
        dists = point_to_plane_distance(pts, plane)
        inliers = np.where(dists < threshold)[0]
        if inliers.size > best_inliers.size:
            best_inliers = inliers
            best_plane = plane
    if best_inliers.size < min_inliers:
        # not reliable
        return None, np.array([], dtype=int)
    return best_plane, best_inliers

def refine_plane_least_squares(pts_in):
    """Refine plane parameters via linear regression on inliers: z = alpha x + beta y + gamma.
       Returns: plane (a,b,c,d) normalized and (alpha,beta,gamma)."""
    xi, yi, zi = pts_in[:,0], pts_in[:,1], pts_in[:,2]
    A = np.column_stack([xi, yi, np.ones_like(xi)])
    theta, _, _, _ = np.linalg.lstsq(A, zi, rcond=None)
    alpha, beta, gamma = theta
    # ax + by + cz + d = 0 with c = -1
    a, b, c, d = alpha, beta, -1.0, gamma
    # normalize (so that (a,b,c) has unit norm)
    nrm = np.sqrt(a*a + b*b + c*c)
    a, b, c, d = a/nrm, b/nrm, c/nrm, d/nrm
    return (a, b, c, d), (alpha, beta, gamma)

# ---------- 3) Extract K=4 planes iteratively ----------
K = 4
threshold = 0.01     # 1 cm tolerance – adjust if needed
num_iters = 5000
min_inliers = max(200, pts_all.shape[0] // (K * 3))  # heuristic lower bound per plane

remaining = pts_all.copy()
global_index = np.arange(N_total)  # track original indices
planes = []         # list of dicts: { 'plane':(a,b,c,d), 'alpha':..., 'beta':..., 'gamma':..., 'inliers_global': np.array }
colors = ["tab:orange", "tab:blue", "tab:green", "tab:red"]

for k in range(K):
    print(f"\n[Stage {k+1}/{K}] RANSAC on {remaining.shape[0]} points ...")
    plane0, inliers_local = ransac_plane(remaining, num_iters=num_iters,
                                         threshold=threshold, min_inliers=min_inliers)
    if plane0 is None or inliers_local.size == 0:
        print("[Warn] RANSAC failed to find a reliable plane; stopping early.")
        break

    # refine on inliers
    inlier_pts = remaining[inliers_local]
    plane_refined, (alpha, beta, gamma) = refine_plane_least_squares(inlier_pts)
    dists = point_to_plane_distance(inlier_pts, plane_refined)
    mean_d, rmse_d = float(np.mean(dists)), float(np.sqrt(np.mean(dists**2)))

    # record with original indices
    inliers_global = global_index[inliers_local]
    planes.append({
        "plane": plane_refined,         # (a,b,c,d), normalized
        "alpha": alpha, "beta": beta, "gamma": gamma,
        "inliers_global": inliers_global,
        "mean_d": mean_d, "rmse_d": rmse_d,
        "count": inliers_global.size
    })

    print(f"[Plane {k+1}] inliers = {inliers_global.size}")
    a,b,c,d = plane_refined
    print(f"  normalized plane: {a:+.6f} x {b:+.6f} y {c:+.6f} z {d:+.6f} = 0")
    print(f"  regression form:  z = {alpha:.6f} x + {beta:.6f} y + {gamma:.6f}")
    print(f"  mean orth dist = {mean_d:.6e}, rmse = {rmse_d:.6e}")

    # remove inliers from 'remaining'
    mask_keep = np.ones(remaining.shape[0], dtype=bool)
    mask_keep[inliers_local] = False  # remove these indices
    remaining = remaining[mask_keep]
    global_index = global_index[mask_keep]

if len(planes) < K:
    print(f"[Info] Found only {len(planes)} planes.")

# ---------- 4) Visualization ----------
# Build a colored scatter: points that belong to the 4 planes vs residual outliers
plane_labels = -np.ones(N_total, dtype=int)  # -1 means not assigned
for k, info in enumerate(planes):
    plane_labels[info["inliers_global"]] = k

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111, projection="3d")

# Plot outliers (if any) in light gray
out_idx = np.where(plane_labels < 0)[0]
if out_idx.size > 0:
    ax.scatter(pts_all[out_idx,0], pts_all[out_idx,1], pts_all[out_idx,2],
               s=3, alpha=0.2, color="0.7")

# Plot each plane's inliers with a distinct color
legend_elements = []
for k, info in enumerate(planes):
    idx = info["inliers_global"]
    clr = colors[k % len(colors)]
    ax.scatter(pts_all[idx,0], pts_all[idx,1], pts_all[idx,2],
               s=4, alpha=0.9, color=clr)
    legend_elements.append(Line2D([0],[0], marker="o", linestyle="None",
                                  markerfacecolor=clr, markeredgecolor=clr,
                                  label=f"Plane {k+1} ({info['count']} pts)"))

# Optional: draw small plane patches for each detected plane (using each plane's inlier bounding box)
for k, info in enumerate(planes):
    idx = info["inliers_global"]
    pc = pts_all[idx]
    # grid from inlier extents
    xmin, xmax = np.percentile(pc[:,0], [5, 95])
    ymin, ymax = np.percentile(pc[:,1], [5, 95])
    Xg, Yg = np.meshgrid(np.linspace(xmin, xmax, 12),
                         np.linspace(ymin, ymax, 12))
    alpha, beta, gamma = info["alpha"], info["beta"], info["gamma"]
    Zg = alpha * Xg + beta * Yg + gamma
    ax.plot_surface(Xg, Yg, Zg, color=colors[k % len(colors)],
                    alpha=0.25, edgecolor="none")

ax.legend(handles=legend_elements, loc="upper left")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_zlabel("z (m)")
ax.set_title("Problem 4(d): Four dominant planes in clean hallway")
plt.tight_layout()
plt.savefig("clean_hallway_four_planes.png", dpi=200)
plt.show()

# ---------- 5) Summary table ----------
print("\n=== Summary of four detected planes ===")
for k, info in enumerate(planes):
    a,b,c,d = info["plane"]
    alpha, beta, gamma = info["alpha"], info["beta"], info["gamma"]
    print(f"[Plane {k+1}] count={info['count']}")
    print(f"  plane (normed): {a:+.6f} x {b:+.6f} y {c:+.6f} z {d:+.6f} = 0")
    print(f"  z = {alpha:.6f} x + {beta:.6f} y + {gamma:.6f}")
    print(f"  mean_d = {info['mean_d']:.6e}, rmse_d = {info['rmse_d']:.6e}")