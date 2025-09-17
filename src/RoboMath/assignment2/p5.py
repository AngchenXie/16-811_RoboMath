import cmath


def muller(f, x0, x1, x2, tol=1e-12, max_iter=100):
    """Müller's method for root finding.

    Parameters
    ----------
    f : function
        Function handle, f(x).
    x0, x1, x2 : complex or float
        Three initial guesses.
    tol : float
        Tolerance for convergence.
    max_iter : int
        Maximum number of iterations.

    Returns
    -------
    root : complex
        Approximate root found by Müller's method.
    """
    for _ in range(max_iter):
        h1 = x1 - x0
        h2 = x2 - x1
        delta1 = (f(x1) - f(x0)) / h1
        delta2 = (f(x2) - f(x1)) / h2
        d = (delta2 - delta1) / (h2 + h1)

        # Quadratic coefficients
        a = d
        b = delta2 + h2 * d
        c = f(x2)

        # Discriminant
        disc = cmath.sqrt(b * b - 4 * a * c)

        # Choose denominator with larger magnitude for stability
        if abs(b + disc) > abs(b - disc):
            denom = b + disc
        else:
            denom = b - disc

        if denom == 0:
            raise ZeroDivisionError("Denominator became zero in Müller iteration.")

        dx = -2 * c / denom
        x3 = x2 + dx

        if abs(dx) < tol:
            return x3

        x0, x1, x2 = x1, x2, x3

    return x2  # best approximation if not converged


# ---------------------------
# Problem 5 (b): Apply to p(x)=x^3+x+1
# ---------------------------
def p(x):
    return x**3 + x + 1


if __name__ == "__main__":
    # Find the real root (near -1)
    root_real = muller(p, -1.5, -1.0, -0.5)
    print("Real root:", root_real)

    # Deflate polynomial to quadratic after finding the real root
    # Polynomial division: (x^3 + x + 1) / (x - root_real)
    # Using synthetic division
    r = root_real
    coeffs = [1, 0, 1, 1]  # coefficients of x^3 + 0*x^2 + x + 1
    b = [coeffs[0]]
    for i in range(1, len(coeffs)):
        b.append(coeffs[i] + b[i - 1] * r)
    # b[-1] should be nearly zero
    quad_coeffs = b[:-1]  # quadratic part

    # Quadratic roots
    a2, a1, a0 = quad_coeffs
    disc = cmath.sqrt(a1 * a1 - 4 * a2 * a0)
    root_c1 = (-a1 + disc) / (2 * a2)
    root_c2 = (-a1 - disc) / (2 * a2)

    print("Complex root 1:", root_c1)
    print("Complex root 2:", root_c2)
