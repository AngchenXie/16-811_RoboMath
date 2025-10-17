"""
16-811: Math Fundamentals for Robotics
Assignment 4 - Problem 1

This script:
1. Computes the analytical and numerical (Euler, RK4, AB4) solutions for dy/dx = 1/(3y^2), y(1)=1.
2. Generates a combined comparison plot (PNG).
3. Exports a LaTeX-ready results table (problem1_table.tex) to include in your report.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================
# 1. Define the ODE and exact solution
# ==========================
def f(x, y):
    """dy/dx = 1/(3y^2)"""
    return 1.0 / (3.0 * (y ** 2))

def y_true(x):
    """Analytical solution: y = x^(1/3)"""
    return np.cbrt(x)


# ==========================
# 2. Integration setup
# ==========================
h = -0.05  # negative step (we integrate from x=1 backward to x=0)
x_desc = np.arange(1.0, -1e-9, h)  # 1.0, 0.95, ..., 0.0
x = np.arange(0.0, 1.0 + 1e-9, 0.05)  # ascending for output


# ==========================
# 3. Euler method
# ==========================
y_euler_desc = [1.0]  # initial condition y(1)=1
for i in range(len(x_desc) - 1):
    y_euler_desc.append(y_euler_desc[-1] + h * f(x_desc[i], y_euler_desc[-1]))


# ==========================
# 4. Runge–Kutta 4 (RK4)
# ==========================
y_rk4_desc = [1.0]
for i in range(len(x_desc) - 1):
    x_n = x_desc[i]
    y_n = y_rk4_desc[-1]
    k1 = f(x_n, y_n)
    k2 = f(x_n + h/2, y_n + h/2 * k1)
    k3 = f(x_n + h/2, y_n + h/2 * k2)
    k4 = f(x_n + h, y_n + h * k3)
    y_rk4_desc.append(y_n + (h/6) * (k1 + 2*k2 + 2*k3 + k4))


# ==========================
# 5. Adams–Bashforth 4 (AB4)
# ==========================
# Given starting values (corresponding to true y = x^(1/3))
y_start_vals = np.array([
    1.04768955317165,  # y(1.15)
    1.03228011545637,  # y(1.10)
    1.01639635681485,  # y(1.05)
    1.0000             # y(1.00)
])

y_ab4_desc = [y_start_vals[-1]]
f_window = [
    f(1.00, y_start_vals[-1]),
    f(1.05, y_start_vals[2]),
    f(1.10, y_start_vals[1]),
    f(1.15, y_start_vals[0]),
]

for i in range(len(x_desc) - 1):
    y_n = y_ab4_desc[-1]
    y_next = y_n + (h / 24.0) * (55*f_window[0] - 59*f_window[1] + 37*f_window[2] - 9*f_window[3])
    y_ab4_desc.append(y_next)

    f_next = f(x_desc[i+1], y_next)
    f_window = [f_next] + f_window[:3]


# ==========================
# 6. Convert descending -> ascending
# ==========================
def to_asc(a):
    return np.array(a)[::-1]

y_euler = to_asc(y_euler_desc)
y_rk4 = to_asc(y_rk4_desc)
y_ab4 = to_asc(y_ab4_desc)
y_exact = y_true(x)


# ==========================
# 7. Create table and save to CSV
# ==========================
df = pd.DataFrame({
    "x": x,
    "Euler": y_euler,
    "RK4": y_rk4,
    "AB4": y_ab4,
    "True": y_exact,
    "Euler_err": np.abs(y_euler - y_exact),
    "RK4_err": np.abs(y_rk4 - y_exact),
    "AB4_err": np.abs(y_ab4 - y_exact),
})

df.to_csv("problem1_results.csv", index=False)
print("✅ Saved numerical results to problem1_results.csv")


# ==========================
# 8. Plot comparison figure
# ==========================
plt.figure(figsize=(7, 5))
plt.plot(x, y_exact, 'k--', label="True $y=x^{1/3}$")
plt.plot(x, y_euler, 'o-', label="Euler")
plt.plot(x, y_rk4, 's-', label="Runge–Kutta 4")
plt.plot(x, y_ab4, '^-', label="Adams–Bashforth 4")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Problem 1: True vs Numerical Solutions (h=0.05)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("problem1_plot.png", dpi=200)
print("✅ Saved plot as problem1_plot.png")


# ==========================
# 9. Generate LaTeX table
# ==========================
def fmt(v): return f"{v:.4f}"
lines = [
    "\\begin{table}[h]",
    "\\centering",
    "\\small",
    "\\begin{tabular}{c|ccccccc}",
    "\\hline",
    "x & Euler Pred y & Runge--Kutta Pred y & Adams--Bashforth Pred y & True y & Euler Error & Runge--Kutta Error & Adams--Bashforth Error\\\\",
    "\\hline"
]

for _, r in df.iloc[::-1].iterrows():
    lines.append(" & ".join([fmt(r[k]) for k in ["x","Euler","RK4","AB4","True","Euler_err","RK4_err","AB4_err"]]) + " \\\\")

lines += [
    "\\hline",
    "\\end{tabular}",
    "\\caption{Comparison of Euler, RK4, and AB4 methods with true $y=x^{1/3}$ ($h=0.05$).}",
    "\\label{tab:prob1}",
    "\\end{table}"
]

with open("problem1_table.tex", "w") as f:
    f.write("\n".join(lines))

print("✅ Exported LaTeX table as problem1_table.tex")
print("All done! You can now include them in your LaTeX file with:")
print("  \\includegraphics[width=0.75\\linewidth]{problem1_plot.png}")
print("  \\input{problem1_table.tex}")