import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ===============================
# Problem 4(c): RANSAC plane fitting (robust to clutter)
# ===============================

# --- 1) Load point cloud ---
data_path = Path("src/RoboMath/assignment3/cluttered_table.txt")
pts = np.loadtxt(data_path)
x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
N = pts.shape[0]

# --- 2) RANSAC plane fitting ---
def fit_plane_from_points(p1, p2, p3):
    """Given 3 points, return plane parameters (a,b,c,d) normalized."""
    v1, v2 = p2 - p1, p3 - p1
    normal = np.cross(v1, v2)
    if np.linalg.norm(normal) == 0:
        return None
    a, b, c = normal
    d = -np.dot(normal, p1)
    # normalize
    norm = np.sqrt(a*a + b*b + c*c)
    return a/norm, b/norm, c/norm, d/norm

def point_to_plane_distance(pts, plane):
    """Compute orthogonal distances of all points to plane ax+by+cz+d=0."""
    a,b,c,d = plane
    num = np.abs(a*pts[:,0] + b*pts[:,1] + c*pts[:,2] + d)
    den = np.sqrt(a*a + b*b + c*c)
    return num / den

# RANSAC parameters
num_iters = 2000
threshold = 0.01  # in meters, tolerance for inliers
best_inliers = []
best_plane = None

for _ in range(num_iters):
    idx = np.random.choice(N, 3, replace=False)
    plane = fit_plane_from_points(pts[idx[0]], pts[idx[1]], pts[idx[2]])
    if plane is None: 
        continue
    dists = point_to_plane_distance(pts, plane)
    inliers = np.where(dists < threshold)[0]
    if len(inliers) > len(best_inliers):
        best_inliers = inliers
        best_plane = plane

print(f"RANSAC selected {len(best_inliers)} inliers out of {N}")

# --- 3) Refine plane using all inliers via least-squares regression ---
inlier_pts = pts[best_inliers]
xi, yi, zi = inlier_pts[:,0], inlier_pts[:,1], inlier_pts[:,2]

A = np.column_stack([xi, yi, np.ones_like(xi)])
theta, _, _, _ = np.linalg.lstsq(A, zi, rcond=None)
alpha, beta, gamma = theta
# Convert to ax+by+cz+d=0
a, b, c, d = alpha, beta, -1.0, gamma

# Distances for inliers
dists_inliers = point_to_plane_distance(inlier_pts, (a,b,c,d))
print("Refined plane (z = alpha*x + beta*y + gamma):")
print(f"  alpha = {alpha:.6f}, beta = {beta:.6f}, gamma = {gamma:.6f}")
print(f"Equivalent ax+by+cz+d=0: a={a:.6f}, b={b:.6f}, c={c:.6f}, d={d:.6f}")
print(f"Mean orthogonal distance (inliers) = {np.mean(dists_inliers):.6e}")
print(f"RMSE orthogonal distance (inliers) = {np.sqrt(np.mean(dists_inliers**2)):.6e}")

# --- 4) Visualization ---
x_min, x_max = np.min(x), np.max(x)
y_min, y_max = np.min(y), np.max(y)
Xg, Yg = np.meshgrid(
    np.linspace(x_min, x_max, 30),
    np.linspace(y_min, y_max, 30),
)
Zg = alpha * Xg + beta * Yg + gamma

pt_color = "tab:gray"
inlier_color = "tab:blue"
plane_color = "tab:orange"

fig = plt.figure(figsize=(7,5))
ax = fig.add_subplot(111, projection="3d")

# Plot all points (light gray), highlight inliers (blue)
ax.scatter(x, y, z, s=4, alpha=0.3, color=pt_color, label="All points")
ax.scatter(xi, yi, zi, s=6, alpha=0.8, color=inlier_color, label="Inliers (table)")

# Plot detected plane
ax.plot_surface(Xg, Yg, Zg, color=plane_color, alpha=0.35, edgecolor="none")

legend_elements = [
    Line2D([0], [0], marker="o", linestyle="None", color=pt_color, label="All points"),
    Line2D([0], [0], marker="o", linestyle="None", color=inlier_color, label="Inliers (table)"),
    Patch(facecolor=plane_color, edgecolor="none", label="Fitted plane"),
]
ax.legend(handles=legend_elements, loc="upper left")

ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_zlabel("z (m)")
ax.set_title("RANSAC plane fit on cluttered table")

plt.tight_layout()
plt.savefig("cluttered_table_ransac.png", dpi=200)
plt.show()