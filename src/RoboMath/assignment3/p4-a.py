import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ===============================
# Problem 4(a): Plane fitting via Normal Equations
# ===============================

# --- 1) Load point cloud ---
# File format:
# x1 y1 z1
# ...
# xn yn zn
data_path = Path("src/RoboMath/assignment3/clear_table.txt")
pts = np.loadtxt(data_path)  # shape: (n, 3)
x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
n = pts.shape[0]

# --- 2) Fit plane by Linear Regression (normal equations) ---
# Model: z = alpha * x + beta * y + gamma
# Build A and solve (A^T A) theta = A^T z
A = np.column_stack([x, y, np.ones_like(x)])
ATA = A.T @ A
ATz = A.T @ z
theta = np.linalg.solve(ATA, ATz)  # theta = [alpha, beta, gamma]
alpha, beta, gamma = theta.tolist()

# Convert to ax + by + cz + d = 0 form for proper (orthogonal) distance computation:
# z = alpha x + beta y + gamma  ->  alpha x + beta y - 1*z + gamma = 0
a, b, c, d = alpha, beta, -1.0, gamma

# --- 3) Errors / Distances ---
# (A) Vertical residuals in z (not the true orthogonal distance)
z_pred = A @ theta
vertical_abs_mean = float(np.mean(np.abs(z - z_pred)))
vertical_rmse = float(np.sqrt(np.mean((z - z_pred) ** 2)))

# (B) True orthogonal point-to-plane distance:
# dist_i = |a x_i + b y_i + c z_i + d| / sqrt(a^2 + b^2 + c^2)
norm_n = np.sqrt(a * a + b * b + c * c)
signed = a * x + b * y + c * z + d
orth_abs = np.abs(signed) / norm_n
orth_mean = float(np.mean(orth_abs))
orth_rmse = float(np.sqrt(np.mean(orth_abs ** 2)))

print("Fitted plane (z = alpha * x + beta * y + gamma):")
print(f"  alpha = {alpha:.6f}, beta = {beta:.6f}, gamma = {gamma:.6f}")
print("Equivalent ax + by + cz + d = 0 form:")
print(f"  a = {a:.6f}, b = {b:.6f}, c = {c:.6f}, d = {d:.6f}")
print()
print("Vertical residuals (not true distances):")
print(f"  Mean(|z - z_hat|) = {vertical_abs_mean:.6e}")
print(f"  RMSE(z)           = {vertical_rmse:.6e}")
print()
print("Orthogonal point-to-plane distances (true geometry):")
print(f"  Mean distance     = {orth_mean:.6e}  (report this)")
print(f"  RMSE distance     = {orth_rmse:.6e}")

# --- 4) Visualization (consistent colors) ---
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Create a plane patch spanning the data extents
x_min, x_max = np.min(x), np.max(x)
y_min, y_max = np.min(y), np.max(y)
Xg, Yg = np.meshgrid(
    np.linspace(x_min, x_max, 30),
    np.linspace(y_min, y_max, 30),
)
Zg = alpha * Xg + beta * Yg + gamma

fig = plt.figure(figsize=(7, 5))
ax = fig.add_subplot(111, projection="3d")

# Colors (choose any you like)
pt_color = "tab:blue"
plane_color = "tab:orange"

# Scatter points
ax.scatter(x, y, z, s=6, alpha=0.8, color=pt_color)

# Plot fitted plane – force the facecolor to match legend
ax.plot_surface(Xg, Yg, Zg, color=plane_color, alpha=0.35, edgecolor="none")

# Legend that matches the actual colors
legend_elements = [
    Line2D([0], [0], marker="o", linestyle="None",
           markerfacecolor=pt_color, markeredgecolor=pt_color,
           label="Point cloud"),
    Patch(facecolor=plane_color, edgecolor="none", label="Fitted plane"),
]
ax.legend(handles=legend_elements, loc="upper left")

ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_zlabel("z (m)")
ax.set_title("Least-squares plane fit (Linear Regression)")
plt.tight_layout()
plt.show()