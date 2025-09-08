#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script: p1.py
Purpose: Perform PA = LDU decomposition on a square and invertible matrix.
Usage example:
    python p1.py --matrix 1 2 3 3 2 1 5 2 1 --size 3
"""

import numpy as np
import argparse

def ldu_decomposition(A):
    """
    Perform LDU decomposition with partial pivoting (row swaps only).
    Input:
        A: square and invertible numpy array
    Returns:
        P, L, D, U such that PA = L D U
    """
    n = A.shape[0]
    U = A.copy().astype(float)
    L = np.eye(n)
    P = np.eye(n)

    for k in range(n):
        # ---------- Partial pivoting ----------
        pivot_row = np.argmax(np.abs(U[k:, k])) + k
        if pivot_row != k:
            # Swap rows in U, P and previously computed L columns
            U[[k, pivot_row], :] = U[[pivot_row, k], :]
            P[[k, pivot_row], :] = P[[pivot_row, k], :]
            if k > 0:
                L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

        # ---------- Fill L and eliminate below ----------
        for i in range(k+1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, :] -= L[i, k] * U[k, :]

    # ---------- Extract D and normalize U ----------
    D = np.diag(np.diag(U))
    U = U / np.diag(D)[:, None]

    return P, L, D, U


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Perform LDU decomposition on a square and invertible matrix."
    )
    parser.add_argument(
        "--matrix", type=float, nargs='+', required=True,
        help="Input matrix elements, row-wise"
    )
    parser.add_argument(
        "--size", type=int, required=True,
        help="Dimension of the square matrix"
    )
    return parser.parse_args()


def main():
    # ---------- Parse input ----------
    args = parse_args()
    if len(args.matrix) != args.size ** 2:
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
