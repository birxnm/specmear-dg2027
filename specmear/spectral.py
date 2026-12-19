"""Diffusion-map operators, dimension selection, drift indicator and Nystrom approximation."""

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh


def sq_dists(X, Y):
    d = np.sum(X * X, 1)[:, None] + np.sum(Y * Y, 1)[None, :] - 2 * X @ Y.T
    return np.maximum(d, 0.0)


def kernel_operator(X, eps):
    """Symmetric diffusion operator A = D^-1/2 K D^-1/2 and stationary weights pi."""
    K = np.exp(-sq_dists(X, X) / eps)
    d = K.sum(1)
    s = 1.0 / np.sqrt(d)
    A = K * s[:, None] * s[None, :]
    return A, d / d.sum()


def top_eigs(A, k):
    """Leading k eigenpairs of a symmetric operator, in descending order."""
    N = A.shape[0]
    w, U = eigh(A, subset_by_index=[N - k, N - 1], driver="evr")
    return w[::-1].copy(), U[:, ::-1].copy()


def diffusion_coords(w, U, pi, m):
    """Time-one diffusion coordinates, stationary component omitted."""
    psi = U[:, 1:m + 1] / np.sqrt(pi)[:, None]
    return psi * w[1:m + 1]


def select_dim(w, m_min, m_max, prev_m=None, kappa=0.1):
    """Largest-eigengap dimension with hysteresis; ties favour the smaller m."""
    gaps = w[m_min:m_max + 1] - w[m_min + 1:m_max + 2]
    best = m_min + int(np.argmax(gaps))
    if prev_m is not None and m_min <= prev_m <= m_max:
        if gaps[best - m_min] <= (1 + kappa) * gaps[prev_m - m_min]:
            best = prev_m
    return best, float(gaps[best - m_min])


def spectral_norm_sym(E):
    """Spectral norm of a symmetric matrix via Lanczos."""
    return float(abs(eigsh(E, k=1, which="LM", return_eigenvectors=False, tol=1e-4)[0]))


def aligned_rho(phi_new, phi_old):
    """Max per-node coordinate error after optimal orthogonal (Procrustes) alignment."""
    U, _, Vt = np.linalg.svd(phi_old.T @ phi_new)
    return float(np.max(np.linalg.norm(phi_new - phi_old @ (U @ Vt), axis=1)))


def plane_landmarks(plane, slot, per_plane):
    """Plane-stratified landmarks: `per_plane` evenly spaced slots in every orbital plane."""
    S = int(slot.max()) + 1
    keep = np.round(np.linspace(0, S, per_plane, endpoint=False)).astype(int)
    return np.where(np.isin(slot, keep))[0]


def nystrom_eigs(X, eps, landmarks, k, rel_tol=1e-10):
    """Nystrom diffusion eigensystem from landmark columns, O(N s^2) after kernel evaluation.

    Returns (w, U, pi) like top_eigs plus stationary weights, or None when an
    approximate degree is non-positive (the caller then falls back to the full kernel).
    """
    B = np.exp(-sq_dists(X, X[landmarks]) / eps)
    W = B[landmarks]
    lw, V = np.linalg.eigh(W)
    keep = lw > rel_tol * lw.max()
    G0 = B @ (V[:, keep] / np.sqrt(lw[keep]))
    d = G0 @ (G0.T @ np.ones(len(X)))
    if np.any(d <= 0):
        return None
    G = G0 / np.sqrt(d)[:, None]
    U, s, _ = np.linalg.svd(G, full_matrices=False)
    return (s ** 2)[:k], U[:, :k], d / d.sum()
