"""Standalone block-structured TMM prototype (does not modify production).

The existing solver materialises the full 2N x 2N transfer matrix

    T_n = [[A_n, -I],
           [ I,   0]]

and forms T_n @ Q.  Since Q is also 2N x 2N, split it as Q = [Q0; Q1] with
Q0, Q1 of shape (N, 2N).  Applying T_n block-wise gives

    T_n @ Q = [[A_n @ Q0 - Q1],
               [Q0          ]]

which is algebraically identical but avoids constructing the full 2N x 2N
matrix and replaces the (2N)^3 dense matmul by an N x N times N x 2N matmul.
The QR step is deliberately left unchanged (same MGS/classical-GS routines
and same accumulation), so equivalence can be checked directly against
``src.tmm.make_tmm_fns`` using identical PRNG keys.

Public API mirrors ``src.tmm.make_tmm_fns``:

    make_block_tmm_fns(M, lattice, E, t, qr_method, qr_interval, burn_in,
                       absent_energy, bcc_column_scale=False)
        -> (tmm_single, tmm_batched)
"""
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import src.config  # noqa: F401  (enables x64 before any jax import)
import jax
import jax.numpy as jnp
import numpy as np

from src.config import ABSENT_ENERGY
from src.lattice import (
    _bcc_coupling_matrix,
    _needs_twisted_bc,
    _sc_inplane_adjacency,
)
from src.tmm import classical_gs_qr, mgs_qr


def make_upper_left_fn(
    M: int,
    lattice: str = "sc",
    E: float = 0.0,
    t: float = 1.0,
    absent_energy: float = ABSENT_ENERGY,
    bcc_column_scale: bool = False,
):
    """Return f(disorder, mask) -> A = upper-left block of T (N, N).

    Formulas mirror ``src.lattice.make_transfer_matrix_fn`` exactly.
    ``bcc_column_scale=True`` additionally replaces the dense
    ``V_inv @ (E I - H_n)`` product by the algebraically identical column
    scaling ``V_inv * (E - eps)[None, :]`` (off-diagonal entries of the
    diagonal matrix are exactly zero).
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
        def upper_left_sc(disorder: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
            eps = jnp.where(mask, disorder, absent_energy)
            hop_mask = jnp.outer(mask.astype(jnp.float64), mask.astype(jnp.float64))
            H_n = jnp.diag(eps) + H_hop * hop_mask
            return (H_n - E * eye_N) / t

        return upper_left_sc

    twisted = _needs_twisted_bc(M)
    matrix_dtype = jnp.complex128 if twisted else jnp.float64
    eye_N = jnp.eye(N, dtype=matrix_dtype)
    V_np = _bcc_coupling_matrix(M, t, twisted=twisted)
    if not twisted:
        V_np = V_np.real
    V_inv = jnp.array(np.linalg.inv(V_np))

    if bcc_column_scale:
        @jax.jit
        def upper_left_bcc_scaled(disorder: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
            eps = jnp.where(mask, disorder, absent_energy)
            return V_inv * (E - eps).astype(matrix_dtype)[None, :]

        return upper_left_bcc_scaled

    @jax.jit
    def upper_left_bcc(disorder: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
        eps = jnp.where(mask, disorder, absent_energy)
        H_n = jnp.diag(eps.astype(matrix_dtype))
        return V_inv @ (E * eye_N - H_n)

    return upper_left_bcc


def make_block_tmm_fns(
    M: int,
    lattice: str = "sc",
    E: float = 0.0,
    t: float = 1.0,
    qr_method: str = "auto",
    qr_interval: int = 1,
    burn_in: int = 0,
    absent_energy: float = ABSENT_ENERGY,
    bcc_column_scale: bool = False,
):
    if qr_interval < 1:
        raise ValueError("qr_interval must be positive")
    if burn_in < 0:
        raise ValueError("burn_in must be nonnegative")
    if burn_in % qr_interval != 0:
        raise ValueError("burn_in must be a multiple of qr_interval")

    N = M * M
    dim = 2 * N
    build_A = make_upper_left_fn(
        M, lattice, E, t,
        absent_energy=absent_energy,
        bcc_column_scale=bcc_column_scale,
    )

    _probe_dis = jnp.zeros(N, dtype=jnp.float64)
    _probe_mask = jnp.ones(N, dtype=bool)
    _mat_dtype = build_A(_probe_dis, _probe_mask).dtype

    def _qr_cusolver(A: jnp.ndarray):
        Q, R = jnp.linalg.qr(A)
        return Q, jnp.abs(jnp.diag(R)).astype(jnp.float64)

    if qr_method == "auto":
        if _mat_dtype == jnp.complex128:
            _orthogonalize = lambda A: mgs_qr(A, reorthogonalize=True)
        else:
            _orthogonalize = classical_gs_qr
    elif qr_method == "classical":
        _orthogonalize = classical_gs_qr
    elif qr_method == "mgs":
        _orthogonalize = lambda A: mgs_qr(A, reorthogonalize=False)
    elif qr_method == "householder":
        _orthogonalize = _qr_cusolver
    else:
        raise ValueError(f"Unknown qr_method: {qr_method}")

    def _tmm_core(key: jax.Array, L: int, W: float, p: float) -> jnp.ndarray:
        W = jnp.float64(W)
        p = jnp.float64(p)
        key_dis, key_dil = jax.random.split(key)

        Q0 = jnp.eye(dim, dtype=_mat_dtype)
        log_norms0 = jnp.zeros(dim, dtype=jnp.float64)

        def apply_transfer_at(n, Q):
            k_dis = jax.random.fold_in(key_dis, n)
            k_dil = jax.random.fold_in(key_dil, n)
            dis_slice = jax.random.uniform(k_dis, (N,), minval=-W / 2.0, maxval=W / 2.0)
            mask_slice = jax.random.uniform(k_dil, (N,)) < p
            A = build_A(dis_slice, mask_slice)
            Q0_block = Q[:N, :]
            Q1_block = Q[N:, :]
            return jnp.concatenate([A @ Q0_block - Q1_block, Q0_block], axis=0)

        def advance(n, Q):
            Q, diag_r = _orthogonalize(apply_transfer_at(n, Q))
            return Q, diag_r

        if qr_interval == 1:
            def production(n, carry):
                Q, log_norms = carry
                Q, diag_r = advance(n, Q)
                return Q, log_norms + jnp.log(diag_r)

            if burn_in == 0:
                _, log_norms = jax.lax.fori_loop(0, L, production, (Q0, log_norms0))
            else:
                def warmup(n, Q):
                    Q, _ = advance(n, Q)
                    return Q

                Q_warm = jax.lax.fori_loop(0, burn_in, warmup, Q0)
                _, log_norms = jax.lax.fori_loop(
                    burn_in, L, production, (Q_warm, log_norms0)
                )
        else:
            n_blocks = L // qr_interval
            warm_blocks = burn_in // qr_interval

            def body_block(block, carry, record):
                Q, log_norms = carry
                product = Q
                for offset in range(qr_interval):
                    product = apply_transfer_at(block * qr_interval + offset, product)
                Q, diag_r = _orthogonalize(product)
                if record:
                    log_norms = log_norms + jnp.log(diag_r)
                return Q, log_norms

            Q_warm, _ = jax.lax.fori_loop(
                0, warm_blocks,
                lambda block, carry: body_block(block, carry, False),
                (Q0, log_norms0),
            )
            Q, log_norms = jax.lax.fori_loop(
                warm_blocks, n_blocks,
                lambda block, carry: body_block(block, carry, True),
                (Q_warm, log_norms0),
            )
            remainder = L % qr_interval

            def finish_remainder(_):
                product = Q

                def body_remainder(offset, product):
                    return apply_transfer_at(n_blocks * qr_interval + offset, product)

                product = jax.lax.fori_loop(0, remainder, body_remainder, product)
                _, diag_r = _orthogonalize(product)
                return log_norms + jnp.log(diag_r)

            log_norms = jax.lax.cond(
                remainder > 0, finish_remainder, lambda _: log_norms, operand=None
            )

        gamma = log_norms / (L - burn_in)
        return jnp.sort(gamma)[::-1]

    tmm_single = jax.jit(_tmm_core)
    tmm_batched = jax.jit(jax.vmap(_tmm_core, in_axes=(0, None, None, None)))
    return tmm_single, tmm_batched
