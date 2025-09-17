import math

import matplotlib.pyplot as plt
import numpy as np


# ----------------------------
# Define the polynomials
# ----------------------------
def p(x, y):
    return 2 * x**2 + 2 * y**2 - 4 * x - 4 * y + 3


def q(x, y):
    return x**2 + y**2 + 2 * x * y - 5 * x - 3 * y + 4


# ----------------------------
# Part (a): Draw zero contours
# ----------------------------
def draw_contours():
    xs = np.linspace(-1, 3, 400)
    ys = np.linspace(-1, 3, 400)
    X, Y = np.meshgrid(xs, ys)

    P = p(X, Y)
    Q = q(X, Y)

    plt.contour(X, Y, P, levels=[0], colors="blue", linewidths=2, label="p=0")
    plt.contour(X, Y, Q, levels=[0], colors="red", linewidths=2, label="q=0")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Zero contours of p(x,y)=0 (blue) and q(x,y)=0 (red)")
    plt.gca().set_aspect("equal", "box")
    plt.grid(True)
    plt.show()


# ----------------------------
# Part (b): Resultant method
# ----------------------------
def resultant_poly_coeffs(x):
    """Return Sylvester matrix S(x) for given x."""
    ap, bp, cp = 2, -4, 2 * x**2 - 4 * x + 3
    aq, bq, cq = 1, (2 * x - 3), (x**2 - 5 * x + 4)

    S = np.array(
        [[ap, bp, cp, 0], [0, ap, bp, cp], [aq, bq, cq, 0], [0, aq, bq, cq]],
        dtype=float,
    )
    return S


def compute_resultant_coeffs():
    # The determinant is a polynomial in x; compute coefficients manually:
    # R(x) = 16x^4 - 48x^3 + 48x^2 - 28x + 11
    return [16, -48, 48, -28, 11]


def solve_intersections():
    coeffs = compute_resultant_coeffs()
    x_roots = np.roots(coeffs)

    intersections = []
    for xr in x_roots:
        if abs(xr.imag) < 1e-10:  # keep only real x
            x_val = xr.real
            # Solve p(x,y)=0 as quadratic in y
            A = 2
            B = -4
            C = 2 * x_val**2 - 4 * x_val + 3
            disc = B * B - 4 * A * C
            if disc < 0:
                continue
            y1 = (-B + math.sqrt(disc)) / (2 * A)
            y2 = (-B - math.sqrt(disc)) / (2 * A)

            for y_val in [y1, y2]:
                if abs(q(x_val, y_val)) < 1e-8:
                    intersections.append((x_val, y_val))

    return intersections


# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    # Part (a): plot contours
    draw_contours()

    # Part (b): compute intersections
    pts = solve_intersections()
    print("Intersection points:")
    for pt in pts:
        print(pt)
