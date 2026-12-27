"""Independent numerical references for the transfer-matrix solver.

These checks deliberately do not call src.lattice to construct the reference
transfer matrices.  They are intended to catch geometry, QR, and normalization
errors before a long production run.

Run with a working JAX installation:
    python scripts/validate_solver.py
    python scripts/validate_solver.py --stress
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401  (must precede jax imports)
import jax
import jax.numpy as jnp

from src.tmm import make_tmm_fns


def sc_reference_matrix(
    M: int, disorder: np.ndarray, mask: np.ndarray, E: float, t: float,
    absent_energy: float,
) -> np.ndarray:
    """Direct NumPy construction of the SC slice transfer matrix."""
    n = M * M
    hop = np.zeros((n, n), dtype=np.float64)
    for i in range(M):
        for j in range(M):
            a = i * M + j
            for b in (i * M + (j + 1) % M, ((i + 1) % M) * M + j):
                hop[a, b] -= t
                hop[b, a] -= t
    occupied = mask.astype(np.float64)
    eps = np.where(mask, disorder, absent_energy)
    h = np.diag(eps) + hop * np.outer(occupied, occupied)
    eye = np.eye(n)
    return np.block([[(h - E * eye) / t, -eye], [eye, np.zeros((n, n))]])


def bcc_reference_coupling(M: int, t: float, twisted: bool) -> np.ndarray:
    """Direct NumPy construction of the BCC forward coupling."""
    n = M * M
    idx = np.arange(n)
    ix, iy = idx // M, idx % M
    v = np.zeros((n, n), dtype=np.complex128)
    for dx in (-1, 1):
        for dy in (-1, 1):
            j = ((ix + dx) % M) * M + (iy + dy) % M
            phase = np.exp(1j * np.pi * (dx + dy) / (2 * M)) if twisted else 1.0
            v[idx, j] += -t * phase
    return v


def bcc_reference_matrix(
    M: int, disorder: np.ndarray, mask: np.ndarray, E: float, t: float,
    absent_energy: float, twisted: bool, physical_twist: bool = False,
) -> np.ndarray:
    """Direct NumPy construction of the BCC slice transfer matrix.

    physical_twist=True uses C_backward=C_forward^dagger, as required for a
    Hermitian Hamiltonian with a transverse boundary twist.  False reproduces
    the legacy identity backward block for baseline comparison.
    """
    n = M * M
    v = bcc_reference_coupling(M, t, twisted)
    eye = np.eye(n, dtype=np.complex128)
    eps = np.where(mask, disorder, absent_energy).astype(np.complex128)
    h = np.diag(eps)
    upper_left = np.linalg.solve(v, E * eye - h)
    if physical_twist:
        upper_right = -np.linalg.solve(v, v.conj().T)
    else:
        upper_right = -eye
    zero = np.zeros((n, n), dtype=np.complex128)
    return np.block([[upper_left, upper_right], [eye, zero]])


def numpy_lyapunov(
    lattice: str, M: int, key: jax.Array, L: int, W: float, p: float,
    E: float = 0.0, t: float = 1.0, absent_energy: float = 1e6,
    physical_twist: bool = False,
) -> np.ndarray:
    """Reference product using NumPy's Householder QR at every slice."""
    key_dis, key_dil = jax.random.split(key)
    n = M * M
    q = np.eye(2 * n, dtype=np.complex128 if lattice == "bcc" else np.float64)
    log_diag = np.zeros(2 * n, dtype=np.float64)
    twisted = lattice == "bcc" and M % 4 == 0
    for step in range(L):
        dis = np.asarray(jax.random.uniform(
            jax.random.fold_in(key_dis, step), (n,), minval=-W / 2, maxval=W / 2
        ))
        mask = np.asarray(jax.random.uniform(jax.random.fold_in(key_dil, step), (n,)) < p)
        if lattice == "sc":
            transfer = sc_reference_matrix(M, dis, mask, E, t, absent_energy)
        else:
            transfer = bcc_reference_matrix(
                M, dis, mask, E, t, absent_energy, twisted, physical_twist
            )
        q, r = np.linalg.qr(transfer @ q)
        log_diag += np.log(np.abs(np.diag(r)))
    return np.sort(log_diag / L)[::-1]


def clean_gamma(lattice: str, M: int, E: float, t: float = 1.0) -> float:
    """Smallest positive Lyapunov exponent of the clean infinite bar.

    The clean SC band is [-6t,6t].  The clean BCC band is [-8t,8t].
    Outside the band the result follows from the Bloch transfer matrix.  A
    transverse BCC twist shifts kx,ky by pi/(2M).
    """
    if lattice == "sc":
        half_bandwidth = 6.0 * t
        slice_extremum = 4.0 * t
        max_coupling = 1.0
    elif lattice == "bcc":
        half_bandwidth = 8.0 * t
        slice_extremum = 0.0
        if M % 4 == 0:
            phi = np.pi / (2 * M)
            k = 2 * np.pi * np.arange(M) / M
            max_coupling = np.max(np.abs(np.cos(k + phi))) ** 2
        else:
            max_coupling = 1.0
    else:
        raise ValueError(lattice)
    if abs(E) <= half_bandwidth * max_coupling:
        return 0.0
    if lattice == "sc":
        return float(np.arccosh((abs(E) - slice_extremum) / (2.0 * t)))
    return float(np.arccosh(abs(E) / (half_bandwidth * max_coupling)))


def bcc_backward_coupling_error(M: int, t: float = 1.0,
                                physical_twist: bool = False) -> float:
    """Check C_backward=C_forward^dagger for a Hermitian BCC Hamiltonian."""
    v = bcc_reference_coupling(M, t, M % 4 == 0)
    if physical_twist:
        backward = v.conj().T
    else:
        # Legacy T has upper-right block -I, hence C_backward=C_forward.
        backward = v
    return float(np.linalg.norm(backward - v.conj().T) / np.linalg.norm(v))


def compare_one(lattice: str, M: int, L: int = 200, W: float = 5.0,
                p: float = 0.8, E: float = 0.0, absent_energy: float = 1e6,
                physical_twist: bool = False, qr_method: str = "auto") -> dict:
    key = jax.random.PRNGKey(20261227 + M)
    single, _ = make_tmm_fns(M, lattice, E=E, qr_method=qr_method,
                             absent_energy=absent_energy)
    actual = np.asarray(single(key, L, W, p))
    reference = numpy_lyapunov(
        lattice, M, key, L, W, p, E=E, absent_energy=absent_energy,
        physical_twist=physical_twist,
    )
    n = M * M
    # The smallest positive exponent controls Lambda_M.
    actual_gamma = actual[n - 1]
    reference_gamma = reference[n - 1]
    return {
        "lattice": lattice, "M": M, "L": L, "W": W, "p": p, "E": E,
        "absent_energy": absent_energy,
        "actual_gamma_min": float(actual_gamma),
        "reference_gamma_min": float(reference_gamma),
        "relative_error": float(abs(actual_gamma - reference_gamma) / abs(reference_gamma)),
        "max_spectrum_error": float(np.max(np.abs(actual - reference))),
        "actual_lambda": float(1 / (M * actual_gamma)),
        "reference_lambda": float(1 / (M * reference_gamma)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stress", action="store_true", help="Include difficult dilution/QR cases")
    args = parser.parse_args()
    print(f"JAX {jax.__version__}; devices={jax.devices()}")
    print("\nClean-lattice analytic checks (p=1, W=0):")
    for lattice, M, E in (("sc", 4, 10.0), ("sc", 4, -10.0),
                          ("bcc", 6, 10.0), ("bcc", 4, 10.0)):
        single, _ = make_tmm_fns(M, lattice, E=E)
        gamma = np.asarray(single(jax.random.PRNGKey(1), 5_000, 0.0, 1.0))[M * M - 1]
        expected = clean_gamma(lattice, M, E)
        print(f"  {lattice.upper()} M={M:2d} E={E:5.1f}: gamma={gamma:.12f}, "
              f"analytic={expected:.12f}, error={abs(gamma-expected):.3e}")

    print("\nBCC backward-coupling Hermiticity errors (relative Frobenius norm):")
    for M in (4, 6, 8):
        legacy = bcc_backward_coupling_error(M, physical_twist=False)
        physical = bcc_backward_coupling_error(M, physical_twist=True)
        print(f"  M={M}: legacy={legacy:.3e}, physical_backward={physical:.3e}")

    print("\nIdentical-disorder comparison against NumPy Householder QR:")
    cases = [
        ("sc", 3, 200, 5.0, 0.8, 0.0, 1e6),
        ("sc", 4, 200, 16.5, 1.0, 0.0, 1e6),
        ("bcc", 6, 10_000, 0.0, 0.8, 3.1, 1e6),
        ("bcc", 5, 10_000, 0.0, 0.8, 3.1, 1e6),
    ]
    if args.stress:
        cases.extend([
            ("sc", 4, 300, 0.0, 0.5, 3.1, 1e6),
            ("sc", 6, 300, 0.0, 0.5, 3.1, 1e6),
            ("sc", 4, 300, 0.0, 0.5, 3.1, 1e3),
            ("bcc", 4, 300, 0.0, 0.5, 3.1, 1e6),
        ])
    for lattice, M, L, W, p, E, absent in cases:
        row = compare_one(lattice, M, L, W, p, E, absent)
        print(f"  {lattice.upper()} M={M:2d} L={L} W={W:4.1f} p={p:.2f} "
              f"Vabs={absent:.0e}: gamma={row['actual_gamma_min']:.10f}, "
              f"ref={row['reference_gamma_min']:.10f}, "
              f"rel.err={row['relative_error']:.3e}, "
              f"Lambda={row['actual_lambda']:.8f}/{row['reference_lambda']:.8f}")


if __name__ == "__main__":
    main()
