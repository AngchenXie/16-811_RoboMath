#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script: p5.py
Purpose:
    Estimate the rigid-body transform (R, t) that aligns 3D points P to Q
    using SVD (Kabsch). Supports clean/noisy synthetic examples, prints
    results, and saves a PNG of the console text.

Usage:
    # Clean example (no noise):
    python p5.py

    # Noisy example (default sigma=0.02):
    python p5.py --noisy

    # Noisy with custom sigma and number of points:
    python p5.py --noisy --sigma 0.05 --n 30

    # Change output image filename:
    python p5.py --noisy --out noisy_runs.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np


# -------------------------
# Core: Kabsch / Procrustes
# -------------------------
def kabsch(P: np.ndarray, Q: np.ndarray):
    """Solve for rigid transform (R, t) that best aligns P to Q (Q ≈ R P + t) using SVD.

    Parameters
    ----------
    P : (3, n) array of source points (columns)
    Q : (3, n) array of target points (columns)

    Returns
    -------
    R : (3, 3) rotation matrix with det(R)=+1
    t : (3,) translation vector
    """
    assert P.shape[0] == 3 and Q.shape[0] == 3 and P.shape[1] == Q.shape[1]
    p_bar = P.mean(axis=1, keepdims=True)  # (3,1)
    q_bar = Q.mean(axis=1, keepdims=True)  # (3,1)
    Pc = P - p_bar
    Qc = Q - q_bar

    # Cross-covariance
    H = Pc @ Qc.T  # (3,3)

    # SVD
    U, _, Vt = np.linalg.svd(H)
    V = Vt.T

    # Enforce det(R)=+1 (avoid reflection)
    D = np.eye(3)
    if np.linalg.det(V @ U.T) < 0:
        D[2, 2] = -1.0

    R = V @ D @ U.T
    t = (q_bar - R @ p_bar).reshape(3)
    return R, t


# -------------------------
# Utilities
# -------------------------
def euler_zyx_to_R(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Rotation matrix from ZYX (yaw-pitch-roll): Rz(alpha) * Ry(beta) * Rx(gamma)"""
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    cg, sg = np.cos(gamma), np.sin(gamma)
    Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rx = np.array([[1, 0, 0], [0, cg, -sg], [0, sg, cg]])
    return Rz @ Ry @ Rx


def fmt_mat(M: np.ndarray, p: int = 6) -> str:
    """Format matrix for pretty printing."""
    rows = ["[" + "  ".join(f"{x:.{p}f}" for x in row) + "]" for row in M]
    return "[\n  " + "\n  ".join(rows) + "\n]"


def fmt_vec(v: np.ndarray, p: int = 6) -> str:
    """Format vector for pretty printing."""
    return "[" + "  ".join(f"{x:.{p}f}" for x in v.ravel()) + "]"


def render_console_to_png(text: str, out_path: str = "rigid_svd_runs.png"):
    """Render console text to PNG image."""
    fig = plt.figure(figsize=(10, 8))
    plt.axis("off")
    plt.text(0.01, 0.99, text, va="top", family="monospace", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# -------------------------
# Main example
# -------------------------
def run_example(
    n: int = 6,
    noisy: bool = False,
    sigma: float = 0.02,
    seed: int = 7,
    out_png: str = "rigid_svd_runs.png",
) -> dict:
    """Run rigid registration example with optional noise."""
    np.random.seed(seed)

    # Random source points
    P = np.random.randn(3, n)

    # Ground truth transform
    R_true = euler_zyx_to_R(alpha=0.7, beta=-0.4, gamma=0.5)
    t_true = np.array([0.8, -1.2, 0.5])

    # Targets: clean + optional noise
    Q_clean = (R_true @ P) + t_true.reshape(3, 1)
    if noisy:
        Q = Q_clean + sigma * np.random.randn(3, n)
    else:
        Q = Q_clean

    # Estimate
    R_hat, t_hat = kabsch(P, Q)

    # Metrics
    rot_err_fro = np.linalg.norm(R_hat - R_true, ord="fro")
    trans_err = np.linalg.norm(t_hat - t_true)
    residual = np.linalg.norm(Q - (R_hat @ P + t_hat.reshape(3, 1)), ord="fro")
    residual_clean = np.linalg.norm(
        Q_clean - (R_hat @ P + t_hat.reshape(3, 1)), ord="fro"
    )

    # Report text (printed and saved to PNG)
    header = f"Rigid registration ({'noisy' if noisy else 'clean'})"
    if noisy:
        header += f"  sigma={sigma:.3f}, n={n}"
    else:
        header += f"  n={n}"
    report = [
        header,
        "R_true =",
        fmt_mat(R_true),
        f"t_true = {fmt_vec(t_true)}",
        "",
        "R_hat =",
        fmt_mat(R_hat),
        f"t_hat = {fmt_vec(t_hat)}",
        "",
        "Errors and residuals:",
        f"||R_hat - R_true||_F = {rot_err_fro:.3e}",
        f"||t_hat - t_true||_2  = {trans_err:.3e}",
    ]
    if noisy:
        report += [
            f"||Q_clean - (R_hat P + t_hat)||_F = {residual_clean:.3e}",
            f"||Q       - (R_hat P + t_hat)||_F = {residual:.3e}",
        ]
    else:
        report += [
            f"||Q - (R_hat P + t_hat)||_F = {residual:.3e}",
        ]
    report_text = "\n".join(report)

    # Print to console
    print(report_text)

    # Save PNG of console output
    render_console_to_png(report_text, out_path=out_png)

    return {
        "R_true": R_true,
        "t_true": t_true,
        "R_hat": R_hat,
        "t_hat": t_hat,
        "rot_err_fro": rot_err_fro,
        "trans_err": trans_err,
        "residual": residual,
        "residual_clean": residual_clean,
        "out_png": out_png,
    }


# -------------------------
# CLI
# -------------------------
def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    ap = argparse.ArgumentParser(
        description="SVD-based rigid registration (Kabsch) demo."
    )
    ap.add_argument("--n", type=int, default=6, help="Number of points")
    ap.add_argument(
        "--noisy", action="store_true", help="Add Gaussian noise to targets"
    )
    ap.add_argument("--sigma", type=float, default=0.02, help="Noise std (if --noisy)")
    ap.add_argument("--seed", type=int, default=7, help="Random seed")
    ap.add_argument(
        "--out", type=str, default="rigid_svd_runs.png", help="Output PNG filename"
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_example(
        n=args.n, noisy=args.noisy, sigma=args.sigma, seed=args.seed, out_png=args.out
    )
