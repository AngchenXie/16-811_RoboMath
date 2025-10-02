import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ===============================
# Problem 4(b): Visualize least-squares plane fit on cluttered_table.txt
# ===============================

# --- 1) Load point cloud ---
data_path = Path("src/RoboMath/assignment3/cluttered_table.txt")
pts = np.loadtxt(data_path)          # shape: (n, 3)
x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
n = pts.shape[0]

# --- 2) Fit plane by Linear Regression (normal equations) ---
# Model: z = alpha * x + beta * y + gamma
A = np.column_stack([x, y, np.ones_like(x)])
ATA = A.T @ A
ATz = A.T @ z
theta = np.linalg.solve(ATA, ATz)    # theta = [alpha, beta, gamma]
alpha, beta, gamma = theta.tolist()

# Convert to ax + by + cz + d = 0 for true orthogonal distances
a, b, c, d = alpha, beta, -1.0, gamma

# --- 3) Residuals / Distances ---
# (A) Vertical residuals (not geometric distance)
z_pred = A @ theta
vertical_abs_mean = float(np.mean(np.abs(z - z_pred)))
vertical_rmse      = float(np.sqrt(np.mean((z - z_pred) ** 2)))

# (B) True orthogonal point-to-plane distance
norm_n  = np.sqrt(a*a + b*b + c*c)
signed  = a * x + b * y + c * z + d
dist_ortho = np.abs(signed) / norm_n
orth_mean  = float(np.mean(dist_ortho))
orth_rmse  = float(np.sqrt(np.mean(dist_ortho**2)))

print("=== 4(b) Cluttered table: Linear Regression fit ===")
print(f"Plane (z = alpha*x + beta*y + gamma):")
print(f"  alpha = {alpha:.6f}, beta = {beta:.6f}, gamma = {gamma:.6f}")
print("Equivalent ax + by + cz + d = 0:")
print(f"  a = {a:.6f}, b = {b:.6f}, c = {c:.6f}, d = {d:.6f}")
print()
print("Vertical residuals (not true distances):")
print(f"  Mean(|z - z_hat|) = {vertical_abs_mean:.6e}")
print(f"  RMSE(z)           = {vertical_rmse:.6e}")
print()
print("Orthogonal point-to-plane distances (true geometry):")
print(f"  Mean distance     = {orth_mean:.6e}")
print(f"  RMSE distance     = {orth_rmse:.6e}")

# --- 4) Visualization (consistent colors) ---
# Build a plane patch spanning data extents
x_min, x_max = np.min(x), np.max(x)
y_min, y_max = np.min(y), np.max(y)
Xg, Yg = np.meshgrid(
    np.linspace(x_min, x_max, 30),
    np.linspace(y_min, y_max, 30),
)
Zg = alpha * Xg + beta * Yg + gamma

pt_color    = "tab:blue"
plane_color = "tab:orange"

fig = plt.figure(figsize=(8, 5.5))
ax = fig.add_subplot(121, projection="3d")

# Scatter points
ax.scatter(x, y, z, s=6, alpha=0.85, color=pt_color)
# Fitted plane surface
ax.plot_surface(Xg, Yg, Zg, color=plane_color, alpha=0.35, edgecolor="none")

# Legend
legend_elements = [
    Line2D([0], [0], marker="o", linestyle="None",
           markerfacecolor=pt_color, markeredgecolor=pt_color, label="Point cloud"),
    Patch(facecolor=plane_color, edgecolor="none", label="Fitted plane"),
]
ax.legend(handles=legend_elements, loc="upper left")

ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_zlabel("z (m)")
ax.set_title("Cluttered table: least-squares plane")

# --- 5) Residual histogram (helps show poor fit under clutter) ---
ax2 = fig.add_subplot(122)
ax2.hist(dist_ortho, bins=40, alpha=0.9)
ax2.set_xlabel("Orthogonal distance to plane (m)")
ax2.set_ylabel("Count")
ax2.set_title("Distribution of orthogonal distances")

fig.suptitle("Problem 4(b) — Linear Regression plane on cluttered table", y=0.98)
plt.tight_layout()
plt.savefig("cluttered_table_fit.png", dpi=200)
plt.show()