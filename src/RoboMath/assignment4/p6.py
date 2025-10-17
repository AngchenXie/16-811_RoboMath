import os
import numpy as np
from scipy.ndimage import distance_transform_edt
from matplotlib import pyplot as plt

# ---------- Prepare output dir ----------
os.makedirs("figures/assignment4", exist_ok=True)

# ---------- Parameters ----------
waypoints = 300
N = 101
OBST = np.array([[20, 30], [60, 40], [70, 85]])
epsilon = np.array([[25], [20], [30]])

# ---------- Build obstacle cost field ----------
obs_cost = np.zeros((N, N))
for i in range(OBST.shape[0]):
    t = np.ones((N, N))
    t[OBST[i, 0], OBST[i, 1]] = 0
    t_cost = distance_transform_edt(t)
    t_cost[t_cost > epsilon[i]] = epsilon[i]
    t_cost = 1 / (2 * epsilon[i]) * (t_cost - epsilon[i]) ** 2
    obs_cost += t_cost

gx, gy = np.gradient(obs_cost)

# ---------- Initialize straight-line path ----------
SX, SY, GX, GY = 10, 10, 90, 90
traj = np.zeros((2, waypoints))
traj[0, 0], traj[1, 0] = SX, SY
dist_x, dist_y = GX - SX, GY - SY
for i in range(1, waypoints):
    traj[0, i] = traj[0, i-1] + dist_x/(waypoints-1)
    traj[1, i] = traj[1, i-1] + dist_y/(waypoints-1)
path = traj.T

def interp_grad(x, y, gx, gy):
    ix, iy = int(np.clip(x, 1, N-2)), int(np.clip(y, 1, N-2))
    return gx[ix, iy], gy[ix, iy]

# ==================================================
# (a) Basic Gradient Descent: visualize iter 1 and converged
# ==================================================
alpha = 0.1
path_a = path.copy()
path_a_iter1 = None
for it in range(200):
    for i in range(1, waypoints-1):
        gx_i, gy_i = interp_grad(path_a[i,0], path_a[i,1], gx, gy)
        path_a[i,0] -= alpha * gx_i
        path_a[i,1] -= alpha * gy_i
    if it == 0:
        path_a_iter1 = path_a.copy()

plt.figure(figsize=(7,6))
plt.imshow(obs_cost.T, origin='lower', cmap='coolwarm')
plt.plot(path[:,0], path[:,1], 'r--', label='Initial')
plt.plot(path_a_iter1[:,0], path_a_iter1[:,1], 'orange', label='After 1 iteration')
plt.plot(path_a[:,0], path_a[:,1], 'g', label='After convergence (200 iters)')
plt.legend()
plt.title('(a) Gradient Descent Path Evolution')
plt.savefig('figures/assignment4/problem6_a_combo.png', dpi=300, bbox_inches='tight')
plt.close()

# ==================================================
# (b) With Smoothness (previous point only)
# ==================================================
alpha = 0.1
w_s = 4.0
path_b = path.copy()
path_b_iter1, path_b_iter50 = None, None

for it in range(200):
    for i in range(1, waypoints-1):
        gx_i, gy_i = interp_grad(path_b[i,0], path_b[i,1], gx, gy)
        smooth_grad = path_b[i,:] - path_b[i-1,:]
        grad_total = np.array([gx_i, gy_i]) + w_s * smooth_grad
        path_b[i,:] -= alpha * grad_total
    if it == 0: path_b_iter1 = path_b.copy()
    if it == 49: path_b_iter50 = path_b.copy()

plt.figure(figsize=(7,6))
plt.imshow(obs_cost.T, origin='lower', cmap='coolwarm')
plt.plot(path[:,0], path[:,1], 'r--', label='Initial')
plt.plot(path_b_iter1[:,0], path_b_iter1[:,1], 'orange', label='After 1 iter')
plt.plot(path_b_iter50[:,0], path_b_iter50[:,1], 'blue', label='After 50 iters')
plt.plot(path_b[:,0], path_b[:,1], 'g', label='After 200 iters')
plt.legend()
plt.title('(b) Gradient Descent with Partial Smoothness')
plt.savefig('figures/assignment4/problem6_b_combo.png', dpi=300, bbox_inches='tight')
plt.close()

# ==================================================
# (c) Full Smoothness (previous + next)
# ==================================================
alpha = 0.1
w_o = 0.8
w_s = 4.0
path_c = path.copy()
path_c_iter100, path_c_iter5000 = None, None

for it in range(5000):
    for i in range(1, waypoints-1):
        gx_i, gy_i = interp_grad(path_c[i,0], path_c[i,1], gx, gy)
        smooth_grad = -path_c[i-1,:] + 2*path_c[i,:] - path_c[i+1,:]
        grad_total = w_o * np.array([gx_i, gy_i]) + w_s * smooth_grad
        path_c[i,:] -= alpha * grad_total
    if it == 99: path_c_iter100 = path_c.copy()
    if it == 4999: path_c_iter5000 = path_c.copy()

plt.figure(figsize=(7,6))
plt.imshow(obs_cost.T, origin='lower', cmap='coolwarm')
plt.plot(path[:,0], path[:,1], 'r--', label='Initial')
plt.plot(path_c_iter100[:,0], path_c_iter100[:,1], 'orange', label='After 100 iters')
plt.plot(path_c_iter5000[:,0], path_c_iter5000[:,1], 'g', label='After 5000 iters')
plt.legend()
plt.title('(c) Full Smoothness Path Optimization')
plt.savefig('figures/assignment4/problem6_c_combo.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ Combination figures saved in figures/assignment4/")