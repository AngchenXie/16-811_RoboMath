import numpy as np
import matplotlib.pyplot as plt

# ---------- 1) Load data ----------
# problem2.txt has 101 lines: y0, y1, ..., y100 in order for x=i/100
y = np.loadtxt("src/RoboMath/assignment3/problem2.txt")            # shape (101,)
x = np.linspace(0.0, 1.0, 101)            # x_i = i/100

# ---------- 2) Build candidate basis ----------
# You can adjust max polynomial degree and max harmonic
max_poly_deg = 3          # try 1,2,3...
max_harm = 5              # try 1..5

basis_funcs = []
basis_names = []

# Polynomials: 1, x, x^2, ..., x^d
for d in range(max_poly_deg + 1):
    basis_funcs.append(lambda t, d=d: t**d)
    basis_names.append(f"x^{d}")

# Trig: cos(k*pi*x), sin(k*pi*x), k=1..max_harm
for k in range(1, max_harm + 1):
    basis_funcs.append(lambda t, k=k: np.cos(np.pi * k * t))
    basis_names.append(f"cos({k}πx)")
    basis_funcs.append(lambda t, k=k: np.sin(np.pi * k * t))
    basis_names.append(f"sin({k}πx)")

m = len(basis_funcs)
A = np.column_stack([phi(x) for phi in basis_funcs])   # 101 x m

# Optional: column normalization to improve conditioning
col_norms = np.linalg.norm(A, axis=0, keepdims=True)
col_norms[col_norms == 0] = 1.0
A_n = A / col_norms

# ---------- 3) Solve normal equations (two basic ways) ----------
# (A) Direct normal equations:
ATA = A_n.T @ A_n
ATy = A_n.T @ y
c_normeq = np.linalg.solve(ATA, ATy)

# (B) Or using lstsq (also basic):
# c_normeq, *_ = np.linalg.lstsq(A_n, y, rcond=None)

# Un-normalize coefficients
c_full = c_normeq / col_norms.ravel()

# ---------- 4) Rank by absolute coefficient magnitude ----------
idx_sorted = np.argsort(-np.abs(c_full))   # descending
topK = 8                                   # keep top 8 candidates for search
cand_idx = idx_sorted[:topK]

# ---------- 5) Try r = 1,2,3 terms; refit and evaluate ----------
def refit_with_indices(indices):
    A_sub = A[:, indices]
    # normal equations on submatrix
    ATA = A_sub.T @ A_sub
    ATy = A_sub.T @ y
    c = np.linalg.solve(ATA, ATy)
    residual = np.linalg.norm(A_sub @ c - y)
    return c, residual

best = {"r": None, "indices": None, "c": None, "res": np.inf}

for r in [1, 2, 3]:
    # Greedy: just take the first r among cand_idx (simplest),
    # or you can try all combinations of r within cand_idx (small search).
    # For simplicity: try all combinations when r <= 3 and topK small.
    import itertools
    for comb in itertools.combinations(cand_idx, r):
        c_r, res_r = refit_with_indices(list(comb))
        if res_r < best["res"]:
            best = {"r": r, "indices": list(comb), "c": c_r, "res": res_r}

# ---------- 6) Report the final minimal model ----------
print("Selected r =", best["r"])
print("Selected basis:")
for j, coeff in zip(best["indices"], best["c"]):
    print(f"  {basis_names[j]:>10s}  coeff = {coeff:.10f}")
print("Residual L2 norm:", best["res"])

# ---------- 7) Plot samples and the fitted curve ----------
xx = np.linspace(0, 1, 1000)
A_plot = np.column_stack([basis_funcs[j](xx) for j in best["indices"]])
yy_fit = A_plot @ best["c"]

plt.figure(figsize=(6,4))
plt.plot(xx, yy_fit, label="Fitted (few-term)", linewidth=2)
plt.scatter(x, y, s=12, label="Samples", zorder=3)
plt.xlabel("x")
plt.ylabel("f(x)")
plt.title("Problem 2: Few-term fit via Normal Equations")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()