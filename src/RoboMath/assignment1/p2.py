#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script: p2.py
Purpose: Perform Singular Value Decomposition (SVD) on a given matrix.
          For any input matrix A (m x n), compute A = U Σ V^T.
          This script prints U, Σ, V^T, singular values, and reconstruction error.

Usage example:
    python p2.py
"""

import numpy as np

def perform_svd(matrix):
    """
    Perform SVD on the given matrix and print the results.

    Parameters
    ----------
    matrix : numpy.ndarray
        The input matrix (m x n).

    Returns
    -------
    U : numpy.ndarray
        Left singular vectors (m x m).
    Sigma : numpy.ndarray
        Singular values in diagonal matrix form (m x n).
    Vt : numpy.ndarray
        Right singular vectors transposed (n x n).
    """
    # Perform SVD using NumPy
    U, S, Vt = np.linalg.svd(matrix, full_matrices=True)
    m, n = matrix.shape

    # Construct the rectangular Sigma matrix
    Sigma = np.zeros((m, n))
    np.fill_diagonal(Sigma, S)

    # Compute reconstruction error (Frobenius norm)
    recon_error = np.linalg.norm(matrix - U @ Sigma @ Vt, ord='fro')

    # Print results
    print("=" * 60)
    print("Input matrix A:\n", matrix)
    print("\nU =\n", np.round(U, 4))
    print("\nΣ =\n", np.round(Sigma, 4))
    print("\nV^T =\n", np.round(Vt, 4))
    print(f"\nSingular values = {np.round(S, 4)}")
    print(f"Reconstruction error (Frobenius norm): {recon_error:.2e}\n")

    return U, Sigma, Vt


if __name__ == "__main__":
    # Example matrices from the assignment
    A1 = np.array([[10, -10, 0],
                   [0, -4, 2],
                   [2, 0, -5]], dtype=float)

    A2 = np.array([[5, -5, 0, 0],
                   [5,  5, 5, 0],
                   [0, -1, 4, 1],
                   [0,  4, -1, 2],
                   [0,  0, 2, 1]], dtype=float)

    A3 = np.array([[1, 1, 1],
                   [10, 2, 9],
                   [8, 0, 7]], dtype=float)

    # Perform SVD on the three matrices
    perform_svd(A1)
    perform_svd(A2)
    perform_svd(A3)
