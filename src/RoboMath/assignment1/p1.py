#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script: p1.py
Purpose: Perform PA = LDU decomposition on a square and invertible matrix.
Usage example:
    python p1.py --matrix 1 2 3 3 2 1 5 2 1 --size 3
"""

import argparse

import numpy as np


def ldu_decomposition(
    A: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Perform LDU decomposition with partial pivoting (row swaps only).

    Input:
        A: square and invertible numpy array
    Returns:
        P, L, D, U such that PA = L D U
    """
    n = A.shape[0]
    U = A.copy().astype(float)
    L = np.eye(n)
    P = np.eye(n)

    def _swap_rows_inplace(M: np.ndarray, i: int, j: int) -> None:
        if i == j:
            return
        tmp = M[i, :].copy()
        M[i, :] = M[j, :]
        M[j, :] = tmp

    for k in range(n):
        # ---------- Partial pivoting ----------
        pivot_row = int(np.argmax(np.abs(U[k:, k])) + k)
        if pivot_row != k:
            # Swap rows in U, P and previously computed L columns (mypy-safe)
            _swap_rows_inplace(U, k, pivot_row)
            _swap_rows_inplace(P, k, pivot_row)
            if k > 0:
                tmpL = L[k, :k].copy()
                L[k, :k] = L[pivot_row, :k]
                L[pivot_row, :k] = tmpL

        # ---------- Fill L and eliminate below ----------
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, :] -= L[i, k] * U[k, :]

    # ---------- Extract D and normalize U ----------
    D = np.diag(np.diag(U))
    U = U / np.diag(D)[:, None]

    return P, L, D, U


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Perform LDU decomposition on a square and invertible matrix."
    )
    parser.add_argument(
        "--matrix",
        type=float,
        nargs="+",
        required=True,
        help="Input matrix elements, row-wise",
    )
    parser.add_argument(
        "--size", type=int, required=True, help="Dimension of the square matrix"
    )
    return parser.parse_args()


def main() -> None:
    """Main function to run LDU decomposition with command line arguments."""
    # ---------- Parse input ----------
    args = parse_args()
    if len(args.matrix) != args.size**2:
        raise ValueError("Number of elements does not match the specified size.")

    A = np.array(args.matrix).reshape(args.size, args.size)
    print("Input matrix A:\n", A)

    # ---------- Perform LDU decomposition ----------
    P, L, D, U = ldu_decomposition(A)

    # ---------- Display results ----------
    print("\nP:\n", P)
    print("L:\n", L)
    print("D:\n", D)
    print("U:\n", U)

    # ---------- Verification ----------
    print("\nVerification: PA =\n", P @ A)
    print("LDU =\n", L @ D @ U)


if __name__ == "__main__":
    main()
