import math


def g(x):
    """Equation reformulated: g(x) = tan(x) - x"""
    return math.tan(x) - x


def gp(x):
    """Derivative: g'(x) = sec^2(x) - 1 = tan^2(x)"""
    t = math.tan(x)
    return t * t


def newton(x0, tol=1e-12, max_iter=100):
    """Newton's method to solve g(x)=0."""
    x = x0
    for k in range(max_iter):
        fx = g(x)
        dfx = gp(x)
        if dfx == 0:
            raise ZeroDivisionError(
                "Derivative is zero, choose a different initial guess."
            )
        x_new = x - fx / dfx
        if abs(x_new - x) < tol and abs(fx) < tol:
            return x_new
        x = x_new
    return x  # return best approximation after max_iter


if __name__ == "__main__":
    # Left root near 15 (in (4π, 4.5π))
    x0_left = 14.0
    root_left = newton(x0_left)
    print("Root left of 15:", root_left)

    # Right root near 15 (in (5π, 5.5π))
    x0_right = 17.2
    root_right = newton(x0_right)
    print("Root right of 15:", root_right)
