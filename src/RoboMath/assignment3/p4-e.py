import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ==========================================
# Problem 4(e): Four walls in cluttered hallway + smoothness metric
# (Stable numbering: Plane i == detection Stage i)
# ==========================================

# ---------- 0) Reproducibility ----------
RNG_SEED = 12345
rng = np.random.default_rng(RNG_SEED)

# ---------- 1) Load point cloud ----------
data_path = Path("src/RoboMath/assignment3/cluttered_hallway.txt")
pts_all = np.loadtxt(data_path)   # shape: (N, 3)
assert pts_all.shape[1] == 3
N_total = pts_all.shape[0]
print(f"[Info] Loaded {N_total} points from {data_path}")

# ---------- 2) Helpers ----------
def fit_plane_from_points(p1, p2, p3):
    """Return normalized plane (a,b,c,d) for ax+by+cz+d=0 given 3 points."""
    v1, v2 = p2 - p1, p3 - p1
    normal = np.cross(v1, v2)
    nrm = np.linalg.norm(normal)
    if nrm == 0:
        return None
    a, b, c = normal / nrm
    d = -np.dot([a, b, c], p1)
    return a, b, c, d

def point_to_plane_distance(pts, plane):
    """Orthogonal distances |ax+by+cz+d| / ||(a,b,c)|| for all points."""
    a, b, c, d = plane
    num = np.abs(a*pts[:,0] + b*pts[:,1] + c*pts[:,2] + d)
    den = np.sqrt(a*a + b*b + c*c)
    return num / den

def ransac_plane(pts, rng, num_iters=6000, threshold=0.012, min_inliers=200):
    """One-shot RANSAC for a dominant plane in 'pts' (robust to clutter, seeded rng)."""
    N = pts.shape[0]
    best_plane, best_inliers = None, np.array([], dtype=int)
    if N < 3:
        return None, best_inliers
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
        return None, np.array([], dtype=int)
    return best_plane, best_inliers

def refine_plane_least_squares(pts_in):
    """Refine plane with linear regression: z = alpha x + beta y + gamma.
       Return normalized plane (a,b,c,d) and (alpha,beta,gamma)."""
    xi, yi, zi = pts_in[:,0], pts_in[:,1], pts_in[:,2]
    A = np.column_stack([xi, yi, np.ones_like(xi)])
    theta, _, _, _ = np.linalg.lstsq(A, zi, rcond=None)
    alpha, beta, gamma = theta
    a, b, c, d = alpha, beta, -1.0, gamma
    nrm = np.sqrt(a*a + b*b + c*c)
    a, b, c, d = a/nrm, b/nrm, c/nrm, d/nrm
    return (a, b, c, d), (alpha, beta, gamma)

# ---------- 3) Detect K=4 planes iteratively (no equal-count assumption) ----------
K = 4
threshold = 0.08     # slightly looser than (d) to tolerate clutter
num_iters = 10000
min_inliers = 200     # allow unbalanced plane sizes

remaining = pts_all.copy()
global_index = np.arange(N_total)
planes = []   # dicts: plane params + stats
colors = ["tab:orange", "tab:blue", "tab:green", "tab:red"]

for k in range(K):
    print(f"\n[Stage {k+1}/{K}] RANSAC on {remaining.shape[0]} points ...")
    plane0, inliers_local = ransac_plane(remaining, rng, num_iters=num_iters,
                                         threshold=threshold, min_inliers=min_inliers)
    if plane0 is None or inliers_local.size == 0:
        print("[Warn] RANSAC failed to find a reliable plane; stopping.")
        break

    inlier_pts = remaining[inliers_local]
    plane_refined, (alpha, beta, gamma) = refine_plane_least_squares(inlier_pts)

    # Smoothness metrics (orthogonal distances on inliers)
    dists = point_to_plane_distance(inlier_pts, plane_refined)
    mean_d = float(np.mean(dists))
    rmse_d = float(np.sqrt(np.mean(dists**2)))
    p95_d  = float(np.percentile(dists, 95))  # robust diagnostic

    # Record (Plane number == Stage number == k+1)
    inliers_global = global_index[inliers_local]
    planes.append({
        "plane": plane_refined,         # normalized (a,b,c,d)
        "alpha": alpha, "beta": beta, "gamma": gamma,
        "inliers_global": inliers_global,
        "count": inliers_global.size,
        "mean_d": mean_d, "rmse_d": rmse_d, "p95_d": p95_d
    })

    a,b,c,d = plane_refined
    print(f"[Plane {k+1}] inliers = {inliers_global.size}")
    print(f"  normalized: {a:+.6f} x {b:+.6f} y {c:+.6f} z {d:+.6f} = 0")
    print(f"  z = {alpha:.6f} x + {beta:.6f} y + {gamma:.6f}")
    print(f"  mean = {mean_d:.6e}, rmse = {rmse_d:.6e}, p95 = {p95_d:.6e}")

    # Remove inliers
    keep_mask = np.ones(remaining.shape[0], dtype=bool)
    keep_mask[inliers_local] = False
    remaining = remaining[keep_mask]
    global_index = global_index[keep_mask]

if len(planes) == 0:
    raise RuntimeError("No planes detected in cluttered hallway.")

# ---------- 4) Rank planes by smoothness and pick the safest ----------
# Smoothness metric: lower RMSE of orthogonal distances => smoother surface
rmse_list = [p["rmse_d"] for p in planes]
best_idx = int(np.argmin(rmse_list))  # 0-based, matches Plane {best_idx+1}
print(f"\n[Decision] Safest plane (smoothest) = Plane {best_idx+1} "
      f"(RMSE = {planes[best_idx]['rmse_d']:.6e})")

# ---------- 5) Visualization: point cloud + four planes (NO highlight here) ----------
labels = -np.ones(N_total, dtype=int)
for k, info in enumerate(planes):
    labels[info["inliers_global"]] = k

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection="3d")

# Plot non-assigned points as light gray
out_idx = np.where(labels < 0)[0]
if out_idx.size > 0:
    ax.scatter(pts_all[out_idx,0], pts_all[out_idx,1], pts_all[out_idx,2],
               s=2, alpha=0.15, color="0.7")

legend_elements = []
for k, info in enumerate(planes):
    idx = info["inliers_global"]
    clr = colors[k % len(colors)]
    # scatter of this plane's inliers
    ax.scatter(pts_all[idx,0], pts_all[idx,1], pts_all[idx,2],
               s=3, alpha=0.95, color=clr)
    legend_elements.append(Line2D([0], [0], marker="o", linestyle="None",
                                  markerfacecolor=clr, markeredgecolor=clr,
                                  label=f"Plane {k+1} (n={info['count']})"))

# Draw small plane patches using inlier extents (visual aid)
for k, info in enumerate(planes):
    pc = pts_all[info["inliers_global"]]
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
ax.set_title("Problem 4(e): Four planes in cluttered hallway")
plt.tight_layout()
plt.savefig("cluttered_hallway_four_planes.png", dpi=200)
plt.show()

# ---------- 6) Smoothness bar chart (you may keep the hatch to indicate the best) ----------
names = [f"P{k+1}" for k in range(len(planes))]
rmse_vals = [p["rmse_d"] for p in planes]
p95_vals  = [p["p95_d"]  for p in planes]

fig2, ax2 = plt.subplots(figsize=(7,4))
bars = ax2.bar(names, rmse_vals)
bars[best_idx].set_hatch("//")   # optional: highlight best in the bar chart
ax2.set_ylabel("RMSE of orthogonal distance (m)")
ax2.set_title("Plane smoothness comparison (lower is smoother)")
for i, v in enumerate(rmse_vals):
    ax2.text(i, v, f"{v:.3e}", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig("cluttered_hallway_smoothness.png", dpi=200)
plt.show()

# ---------- 7) Visualize ONLY the safest plane (separate figure) ----------
best = planes[best_idx]
pc_best = pts_all[best["inliers_global"]]

xmin, xmax = np.percentile(pc_best[:,0], [5, 95])
ymin, ymax = np.percentile(pc_best[:,1], [5, 95])
Xg, Yg = np.meshgrid(np.linspace(xmin, xmax, 22),
                     np.linspace(ymin, ymax, 22))
Zg = best["alpha"] * Xg + best["beta"] * Yg + best["gamma"]

fig3 = plt.figure(figsize=(7,5))
ax3 = fig3.add_subplot(111, projection="3d")
plane_color = "tab:green"
ax3.scatter(pc_best[:,0], pc_best[:,1], pc_best[:,2],
            s=5, alpha=0.95, color=plane_color, label=f"Inliers (n={pc_best.shape[0]})")
ax3.plot_surface(Xg, Yg, Zg, color=plane_color, alpha=0.30, edgecolor="none")
ax3.set_title(f"Problem 4(e): Safest plane only (Plane {best_idx+1})")
ax3.set_xlabel("x (m)")
ax3.set_ylabel("y (m)")
ax3.set_zlabel("z (m)")
ax3.legend(handles=[
    Line2D([0],[0], marker="o", linestyle="None",
           markerfacecolor=plane_color, markeredgecolor=plane_color,
           label="Inliers"),
    Patch(facecolor=plane_color, edgecolor="none", label="Fitted plane")
], loc="upper left")
plt.tight_layout()
plt.savefig("cluttered_hallway_safest_plane_only.png", dpi=200)
plt.show()