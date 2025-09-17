import math

# ------------------------------
# (a) Divided differences interpolation
# ------------------------------


def divided_diff(x_nodes, y_nodes):
    """
    Input:
        x_nodes: list of nodes [x0, x1, ..., xn]
        y_nodes: list of function values [f(x0), f(x1), ..., f(xn)]
    Output:
        coef: Newton form coefficients [c0, c1, ..., cn]
    """
    n = len(x_nodes)
    coef = y_nodes[:]  # copy
    # Build the divided difference table (in-place, 1D compressed)
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            coef[i] = (coef[i] - coef[i - 1]) / (x_nodes[i] - x_nodes[i - j])
    return coef


def newton_eval(x, x_nodes, coef):
    """Evaluate Newton interpolation polynomial at point x."""
    n = len(coef)
    result = coef[-1]
    for k in range(n - 2, -1, -1):
        result = result * (x - x_nodes[k]) + coef[k]
    return result


# ------------------------------
# (b) Interpolation of cos(pi x) at x = 0.3
# ------------------------------


def part_b():
    x_nodes = [0.0, 1 / 8, 1 / 4, 3 / 8, 1 / 2]
    y_nodes = [math.cos(math.pi * x) for x in x_nodes]
    coef = divided_diff(x_nodes, y_nodes)
    x = 0.3
    val = newton_eval(x, x_nodes, coef)
    print("(b) Interpolated value at x=0.3:", val)
    print("(b) True value cos(pi*0.3):", math.cos(math.pi * 0.3))


# ------------------------------
# (c) f(x) = 2/(1+9x^2) at x = 0.07
# ------------------------------


def f(x):
    return 2.0 / (1 + 9 * x * x)


def nodes_for_n(n):
    """Uniform nodes on [-1,1]"""
    return [-1 + 2 * i / n for i in range(n + 1)]


def part_c():
    x = 0.07
    for n in [2, 4, 40]:
        X = nodes_for_n(n)
        Y = [f(xx) for xx in X]
        coef = divided_diff(X, Y)
        val = newton_eval(x, X, coef)
        print(f"(c) n={n}, interpolated value at 0.07:", val)
    print("(c) True value f(0.07):", f(0.07))


# ------------------------------
# (d) Maximum interpolation error on [-1,1]
# ------------------------------


def max_interp_error(n, gridN=20001):
    X = nodes_for_n(n)
    Y = [f(xx) for xx in X]
    coef = divided_diff(X, Y)
    xs = [-1 + 2 * i / (gridN - 1) for i in range(gridN)]
    max_err = 0.0
    for xx in xs:
        pn = newton_eval(xx, X, coef)
        err = abs(f(xx) - pn)
        if err > max_err:
            max_err = err
    return max_err


def part_d():
    ns = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 40]
    print("(d) Maximum error estimates:")
    for n in ns:
        err = max_interp_error(n)
        print(f"  n={n}, E_n={err}")


# ------------------------------
# Main
# ------------------------------

if __name__ == "__main__":
    part_b()
    print()
    part_c()
    print()
    part_d()
