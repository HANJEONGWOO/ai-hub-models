# SPDX-License-Identifier: BSD-3-Clause
"""Fit symmetric V2 or V4 decoder centroids to pooled attention statistics."""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def solve(gram: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve ordered least squares from X.T @ X and X.T @ y for one LUT.

    Column j of X combines the positive code n+j and negative code n-1-j
    with opposite signs. Pool both statistics over all participating query
    heads and documents before calling this function.
    """
    gram = np.asarray(gram, dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64)
    n = rhs.size
    if n not in (2, 8) or rhs.shape != (n,) or gram.shape != (n, n):
        raise ValueError("Expected 2 or 8 positive centroid variables")
    if not np.isfinite(gram).all() or not np.isfinite(rhs).all():
        raise ValueError("Non-finite calibration statistics")

    scale = float(np.max(np.abs(gram))) or 1.0
    gram = gram / scale
    with np.errstate(over="ignore"):
        rhs = rhs / scale
    tol = 16 * n * np.finfo(np.float64).eps
    if not np.isfinite(rhs).all() or not np.allclose(gram, gram.T, atol=tol, rtol=0):
        raise ValueError("Invalid scale or asymmetric Gram matrix")

    # Build an equivalent small least-squares system B, t with B.T B = G
    # and B.T t = rhs. Keep only the observed subspace for unused codes.
    eigenvalues, vectors = np.linalg.eigh((gram + gram.T) / 2)
    if eigenvalues[0] < -tol:
        raise ValueError("Gram matrix must be positive semidefinite")
    keep = eigenvalues > tol
    basis = vectors[:, keep].T
    projected = basis @ rhs
    if not np.allclose(
        basis.T @ projected, rhs, rtol=0, atol=tol * np.max(np.abs(rhs))
    ):
        raise ValueError("Right-hand side outside Gram matrix range")

    # a = tril(1) @ increments imposes 0 <= a[0] <= ... <= a[n-1].
    if keep.any():
        roots = np.sqrt(eigenvalues[keep])
        design = roots[:, None] * basis
        increments, _ = nnls(design @ np.tri(n), projected / roots)
        positive = np.cumsum(increments)
    else:
        positive = np.zeros(n)

    # Solve in real numbers, then enforce strict ordering at FP16 precision.
    # The first entry and every tied entry must exceed its predecessor.
    if not np.isfinite(positive).all() or positive[-1] > np.finfo(np.float16).max:
        raise ValueError("Centroids exceed the finite FP16 range")
    code = positive.astype(np.float16)
    previous = np.float16(0)
    for j, value in enumerate(code):
        if value <= previous:
            if previous == np.finfo(np.float16).max:
                raise ValueError("No larger finite FP16 centroid")
            code[j] = np.nextafter(previous, np.float16(np.inf))
        previous = code[j]
    return np.concatenate((-code[::-1], code))
