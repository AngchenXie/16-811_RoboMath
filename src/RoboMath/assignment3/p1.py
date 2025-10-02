import numpy as np
import matplotlib.pyplot as plt

# Define interval and function
L = np.pi / 2
x = np.linspace(-L, L, 400)
f = np.sin(x) - 0.5

# Plot the function
plt.figure(figsize=(6,4))
# Use \frac instead of \tfrac (matplotlib mathtext does not support \tfrac)
plt.plot(x, f, label=r"$f(x) = \sin(x) - \frac{1}{2}$", color="blue", linewidth=2)

# Mark key points
plt.scatter([0, L, -L], [np.sin(0)-0.5, np.sin(L)-0.5, np.sin(-L)-0.5],
            color="red", zorder=5)
plt.text(0, -0.5, "(0, -0.5)", ha="left", va="bottom")
plt.text(L, 0.5, r"($\pi/2$, 0.5)", ha="left", va="bottom")
plt.text(-L, -1.5, r"(-$\pi/2$, -1.5)", ha="right", va="top")

# Add axes lines
plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
plt.axvline(0, color="black", linewidth=0.8, linestyle="--")

# Labels and title
plt.xlabel("x")
plt.ylabel("f(x)")
plt.title("Plot of f(x) = sin(x) - 0.5 on [-π/2, π/2]")

# Legend and grid
plt.legend()
plt.grid(True)
plt.show()