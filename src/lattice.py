"""
Transfer matrix construction for SC and BCC tight-binding lattices.

Each lattice provides a factory `make_transfer_matrix_fn(M, lattice, E, t)`
that returns a JIT-compiled function:

    transfer_matrix(disorder: (N,), mask: (N,)) -> (2N, 2N) float64 or complex128

where N = M*M is the number of sites in the M×M cross-section.

Transfer matrix form (both lattices):

    T_n = [ V^{-1}(E·I - H_n)   -I ]
          [        I              0  ]

For SC:  V = -t·I  →  V^{-1}(E·I - H_n) = (H_n - E·I)/t
For BCC: V = sum of 4 shift permutations (pre-inverted once at factory time).
Untwisted BCC matrices are real symmetric and use float64.  For M divisible by
4, a twist in both transverse directions removes the zero eigenvalues of V and
requires complex128.  Production BCC scans use odd, untwisted M.

Site dilution is encoded solely in H_n: absent sites (mask=False) receive
on-site energy ABSENT_ENERGY >> bandwidth, effectively decoupling them.
The coupling matrix V is held static (independent of mask) for both lattices.
This is the "high-energy impurity" approximation, standard in TMM literature:
the amplitude at absent sites is O(t / ABSENT_ENERGY) → 0 as ABSENT_ENERGY → ∞.

BCC NOTE: The BCC coupling matrix V has eigenvalues
    λ_{kx,ky} = -4t·cos(2πkx/M)·cos(2πky/M)
which are zero when M is divisible by 4 (kx or ky = M/4). For those M
we apply a twisted boundary condition with phase φ = π/(2M) in BOTH x and y
directions, giving:
    λ_{kx,ky} = -4t·cos(π/(2M)+2πkx/M)·cos(π/(2M)+2πky/M)
which is never zero (the zero-condition kx=(M-1)/4+nM/2 has no integer solutions).
Odd M are untwisted and recommended for production, matching the BCC benchmark
literature.  Even M not divisible by four are also real in this convention;
M ∈ {4,8,12,...} require the twisted complex path and are not used for production.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from src.config import ABSENT_ENERGY


# ---------------------------------------------------------------------------
# Static geometry helpers (called at Python level, not inside JIT)
# ---------------------------------------------------------------------------

def _sc_inplane_adjacency(M: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (row_idx, col_idx) arrays for SC in-plane nearest-neighbor pairs
    in an M×M periodic cross-section.

    Strategy: for each site, emit only its RIGHT and DOWN bond.
    This generates each undirected bond exactly once, including PBC wrap-arounds,
    and is correct for all M ≥ 2.  (Upper-triangle filtering double-counts
    PBC bonds when M = 2, where left-neighbour = right-neighbour.)

    The caller symmetrises with H[rows,cols] = H[cols,rows] = -t.
    """
    rows, cols = [], []
    for i in range(M):
        for j in range(M):
            idx   = i * M + j
            right = i * M + (j + 1) % M     # right in y-direction (PBC)
            down  = ((i + 1) % M) * M + j   # down  in x-direction (PBC)
            rows.extend([idx, idx])
            cols.extend([right, down])
    return np.array(rows), np.array(cols)


def _bcc_coupling_matrix(M: int, t: float, twisted: bool) -> np.ndarray:
    """
    Compute the BCC inter-layer coupling matrix V (N×N, complex128).

    For BCC, site (ix, iy) in slice n connects to sites (ix+dx, iy+dy) mod M
    in slice n+1, for (dx, dy) ∈ {(±1, ±1)}.

    twisted=True applies a phase exp(iπ(dx+dy)/(2M)) per bond, twisting in BOTH
    x and y directions. This shifts ALL k-points: the zero condition becomes
    kx = (M-1)/4 + nM/2, which has no integer solutions for any M.

    Twisting x only (the naive fix) leaves ky = M/4 zero eigenvalues intact
    because the y-direction eigenvalue factor cos(2πky/M) is unchanged.
    """
    N = M * M
    indices = np.arange(N)
    ix = indices // M
    iy = indices % M

    V = np.zeros((N, N), dtype=np.complex128)
    for dx in (-1, +1):
        for dy in (-1, +1):
            jx = (ix + dx) % M
            jy = (iy + dy) % M
            j_idx = jx * M + jy
            # Twist in both x and y: phase = exp(iπ(dx+dy)/(2M))
            # This gives λ = -4t·cos(π/(2M)+2πkx/M)·cos(π/(2M)+2πky/M), never 0.
            phase = np.exp(1j * np.pi * (dx + dy) / (2 * M)) if twisted else 1.0
            V[indices, j_idx] += -t * phase

    return V


def _needs_twisted_bc(M: int) -> bool:
    """BCC V is singular for M divisible by 4 (zero eigenvalue at kx = M/4)."""
    return M % 4 == 0


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_transfer_matrix_fn(
    M: int,
    lattice: str,
    E: float = 0.0,
    t: float = 1.0,
    absent_energy: float = ABSENT_ENERGY,
):
    """
    Return a JIT-compiled function  f(disorder, mask) -> (2N, 2N) complex128
    that builds the transfer matrix for one slice.

    Parameters
    ----------
    M       : cross-section width (bar is M×M × L)
    lattice : "sc" or "bcc"
    E       : energy (Fermi level)
    t       : hopping amplitude (sets the energy unit)
    """
    if lattice not in ("sc", "bcc"):
        raise ValueError(f"lattice must be 'sc' or 'bcc', got '{lattice}'")

    N = M * M

    if lattice == "sc":
        # SC Hamiltonian is real for real E and t: use float64 throughout.
        # On consumer GPUs (RTX 5090) complex128 runs at ~1/128 of FP32 speed
        # (emulated FP64 × 2); float64 is ~1/64.  SC needs no complex arithmetic.
        eye_N = jnp.eye(N, dtype=jnp.float64)

        rows_np, cols_np = _sc_inplane_adjacency(M)
        H_hop_np = np.zeros((N, N), dtype=np.float64)
        H_hop_np[rows_np, cols_np] = -t
        H_hop_np[cols_np, rows_np] = -t
        H_hop = jnp.array(H_hop_np)

        @jax.jit
        def _transfer_matrix_sc(disorder: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
            eps = jnp.where(mask, disorder, absent_energy)
            hop_mask = jnp.outer(mask.astype(jnp.float64), mask.astype(jnp.float64))
            H_n = jnp.diag(eps) + H_hop * hop_mask  # (N,N) float64

            # V = -t·I  →  V^{-1}(E·I − H_n) = (H_n − E·I)/t
            upper_left = (H_n - E * eye_N) / t      # float64
            top    = jnp.concatenate([upper_left, -eye_N], axis=1)
            bottom = jnp.concatenate([eye_N,  jnp.zeros_like(eye_N)], axis=1)
            return jnp.concatenate([top, bottom], axis=0)   # (2N,2N) float64

        return _transfer_matrix_sc

    else:  # bcc
        # Only twisted transverse boundaries require complex arithmetic.  For
        # M not divisible by four the coupling is real symmetric, so retaining
        # float64 both avoids unnecessary complex work and permits the fast,
        # validated real QR path.
        twisted = _needs_twisted_bc(M)
        matrix_dtype = jnp.complex128 if twisted else jnp.float64
        eye_N = jnp.eye(N, dtype=matrix_dtype)

        V_np = _bcc_coupling_matrix(M, t, twisted=twisted)
        if not twisted:
            V_np = V_np.real
        V_inv_np = np.linalg.inv(V_np)
        V_inv = jnp.array(V_inv_np)  # captured as constant

        @jax.jit
        def _transfer_matrix_bcc(disorder: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
            eps = jnp.where(mask, disorder, absent_energy)
            H_n = jnp.diag(eps.astype(matrix_dtype))
            upper_left = V_inv @ (E * eye_N - H_n)
            top    = jnp.concatenate([upper_left, -eye_N], axis=1)
            bottom = jnp.concatenate([eye_N,  jnp.zeros_like(eye_N)], axis=1)
            return jnp.concatenate([top, bottom], axis=0)   # (2N,2N)

        return _transfer_matrix_bcc


def make_upper_left_fn(
    M: int,
    lattice: str,
    E: float = 0.0,
    t: float = 1.0,
    absent_energy: float = ABSENT_ENERGY,
):
    """Return f(disorder, mask) -> A, the upper-left block of T.

    With T = [[A, -I], [I, 0]], applying T block-wise to Q = [Q0; Q1] gives
    [[A @ Q0 - Q1], [Q0]], so the full 2N x 2N transfer matrix need not be
    materialized in production.
    """
    if lattice not in ("sc", "bcc"):
        raise ValueError(f"lattice must be 'sc' or 'bcc', got '{lattice}'")

    N = M * M

    if lattice == "sc":
        eye_N = jnp.eye(N, dtype=jnp.float64)
        rows_np, cols_np = _sc_inplane_adjacency(M)
        H_hop_np = np.zeros((N, N), dtype=np.float64)
        H_hop_np[rows_np, cols_np] = -t
        H_hop_np[cols_np, rows_np] = -t
        H_hop = jnp.array(H_hop_np)

        @jax.jit
        def _upper_left_sc(disorder: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
            eps = jnp.where(mask, disorder, absent_energy)
            hop_mask = jnp.outer(mask.astype(jnp.float64), mask.astype(jnp.float64))
            H_n = jnp.diag(eps) + H_hop * hop_mask
            return (H_n - E * eye_N) / t

        return _upper_left_sc

    twisted = _needs_twisted_bc(M)
    matrix_dtype = jnp.complex128 if twisted else jnp.float64
    V_np = _bcc_coupling_matrix(M, t, twisted=twisted)
    if not twisted:
        V_np = V_np.real
    V_inv = jnp.array(np.linalg.inv(V_np))

    @jax.jit
    def _upper_left_bcc(disorder: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
        eps = jnp.where(mask, disorder, absent_energy)
        # V_inv @ diag(E - eps), written as an elementwise column scale.
        return V_inv * (E - eps).astype(matrix_dtype)[None, :]

    return _upper_left_bcc


def make_upper_left_apply_fn(
    M: int,
    lattice: str,
    E: float = 0.0,
    t: float = 1.0,
    absent_energy: float = ABSENT_ENERGY,
):
    """Return ``apply(disorder, mask, Q) -> A @ Q`` without forming ``A``.

    SC uses the four in-plane nearest-neighbor rolls.  Untwisted BCC uses the
    analytic two-dimensional Fourier eigenvalues of the static coupling
    matrix.  The twisted complex BCC path falls back to the validated dense
    inverse.  This is an algebraic optimization only; callers must validate
    the floating-point difference before production use.
    """
    if lattice not in ("sc", "bcc"):
        raise ValueError(f"lattice must be 'sc' or 'bcc', got {lattice}")
    N = M * M

    if lattice == "sc":
        @jax.jit
        def _apply_sc(
            disorder: jnp.ndarray, mask: jnp.ndarray, Q: jnp.ndarray
        ) -> jnp.ndarray:
            eps = jnp.where(mask, disorder, absent_energy)
            Q_grid = Q.reshape(M, M, -1)
            mask_grid = mask.reshape(M, M, 1)
            neighbors = (
                jnp.roll(Q_grid, 1, axis=0) * jnp.roll(mask_grid, 1, axis=0)
                + jnp.roll(Q_grid, -1, axis=0) * jnp.roll(mask_grid, -1, axis=0)
                + jnp.roll(Q_grid, 1, axis=1) * jnp.roll(mask_grid, 1, axis=1)
                + jnp.roll(Q_grid, -1, axis=1) * jnp.roll(mask_grid, -1, axis=1)
            )
            neighbors = mask_grid * neighbors
            return (eps - E)[:, None] * Q / t - neighbors.reshape(N, -1)

        return _apply_sc

    twisted = _needs_twisted_bc(M)
    matrix_dtype = jnp.complex128 if twisted else jnp.float64
    if twisted:
        V_np = _bcc_coupling_matrix(M, t, twisted=True)
        V_inv = jnp.array(np.linalg.inv(V_np))

        @jax.jit
        def _apply_bcc_twisted(
            disorder: jnp.ndarray, mask: jnp.ndarray, Q: jnp.ndarray
        ) -> jnp.ndarray:
            eps = jnp.where(mask, disorder, absent_energy).astype(matrix_dtype)
            return V_inv @ ((E - eps)[:, None] * Q)

        return _apply_bcc_twisted

    k = 2.0 * jnp.pi * jnp.arange(M, dtype=jnp.float64) / M
    eigenvalues = -4.0 * t * jnp.cos(k)[:, None] * jnp.cos(k)[None, :]
    inverse_eigenvalues = (1.0 / eigenvalues)[:, : M // 2 + 1]

    @jax.jit
    def _apply_bcc_real(
        disorder: jnp.ndarray, mask: jnp.ndarray, Q: jnp.ndarray
    ) -> jnp.ndarray:
        eps = jnp.where(mask, disorder, absent_energy)
        scaled = (E - eps)[:, None] * Q
        transformed = jnp.fft.rfft2(scaled.reshape(M, M, -1), axes=(0, 1))
        transformed = transformed * inverse_eigenvalues[:, :, None]
        return jnp.fft.irfft2(
            transformed, s=(M, M), axes=(0, 1)
        ).reshape(N, -1)

    return _apply_bcc_real

