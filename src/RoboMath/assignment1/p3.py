#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script: p3.py
Purpose: Solve linear systems A x = b using SVD and pseudoinverse.
         This script computes the pseudoinverse solution x_svd for the system A x = b,
         analyzes the matrix properties (rank, nullity, singular values), and computes
         the residual norm. It supports both built-in examples and custom input.

Usage examples:
    # Run built-in examples
    python p3.py --example a
    python p3.py --example b  
    python p3.py --example c
"""

import argparse
import numpy as np

def svd_pinv_solution(A: np.ndarray, b: np.ndarray, rtol: float = None):
    """Compute pseudoinverse solution and analysis via SVD."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    m, n = A.shape

    # SVD
    U, S, Vt = np.linalg.svd(A, full_matrices=True)
    smax = S[0] if S.size > 0 else 0.0
    eps = np.finfo(float).eps
    tol = rtol if rtol is not None else max(m, n) * eps * max(1.0, smax)

    rank = int(np.sum(S > tol))
    nullity = n - rank

    # Pseudoinverse Sigma^+
    Sigma_pinv = np.zeros((n, m))
    for i, s in enumerate(S):
        if s > tol:
            Sigma_pinv[i, i] = 1.0 / s

    x_svd = Vt.T @ Sigma_pinv @ U.T @ b
    residual_norm = float(np.linalg.norm(A @ x_svd - b, 2))

    return x_svd, S, rank, nullity, residual_norm


def main():
    parser = argparse.ArgumentParser(description="Solve A x = b using SVD.")
    parser.add_argument("--example", choices=["a", "b", "c"], help="Run built-in example (a|b|c).")
    parser.add_argument("--shape", nargs=2, type=int, metavar=("m", "n"),
                        help="Shape of A for custom input.")
    parser.add_argument("--A", nargs="+", type=float, help="Entries of A in row-major order.")
    parser.add_argument("--b", nargs="+", type=float, help="Entries of b (length m).")
    parser.add_argument("--precision", type=int, default=6, help="Printing precision.")
    args = parser.parse_args()

    if args.example:
        if args.example == "a":
            A = np.array([[10, -10, 0],
                          [0, -4, 2],
                          [2, 0, -5]], float)
            b = np.array([10, 2, 13], float)
        elif args.example == "b":
            A = np.array([[1, 1, 1],
                          [10, 2, 9],
                          [8, 0, 7]], float)
            b = np.array([1, 3, 1], float)
        else:  # "c"
            A = np.array([[1, 1, 1],
                          [10, 2, 9],
                          [8, 0, 7]], float)
            b = np.array([3, 2, 2], float)
    else:
        if args.shape is None or args.A is None or args.b is None:
            raise SystemExit("For custom input, use --shape m n --A ... --b ...")
        m, n = args.shape
        A = np.array(args.A, dtype=float).reshape(m, n)
        b = np.array(args.b, dtype=float)

    x_svd, S, rank, nullity, residual = svd_pinv_solution(A, b)

    np.set_printoptions(precision=args.precision, suppress=True)
    print("A =\n", A)
    print("b =\n", b)
    print("Singular values =", S)
    print("Rank =", rank, " Nullity =", nullity)
    print("x_svd =\n", x_svd)
    print("Residual norm =", residual)


if __name__ == "__main__":
    main()
