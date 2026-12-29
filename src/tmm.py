"""
Transfer Matrix Method (TMM) with QR stabilization.

Core algorithm
--------------
The Lyapunov exponents of the quasi-1D bar are extracted via the
QR-stabilized product of random transfer matrices (Pichard & Sarma 1981,
MacKinnon & Kramer 1983).

    γ_i = lim_{L→∞} (1/L) Σ_n log|R^{(n)}_{ii}|

where R^{(n)} is the upper-triangular factor from the QR decomposition
at step n.

The quasi-1D localization length is:
    ξ_M = 1 / γ_{N-1}   (N = M², the (N-1)-th entry in 0-indexed descending array)

Modified Gram-Schmidt (MGS) orthogonalization is applied at EVERY step to
prevent overflow. MGS always gives positive diagonal R entries, so no sign
fix is needed. MGS is implemented via lax.scan over columns (pure JAX ops),
avoiding the cuSOLVER custom-call overhead that made jnp.linalg.qr inside
a fori_loop take ~40 ms/step × 100k steps ≈ 4800 s.

GPU parallelism strategy
------------------------
The sequential loop cannot be parallelized within a single bar. Parallelism
comes entirely from running B independent disorder realizations concurrently
via jax.vmap.

Loop implementation: lax.fori_loop(0, L, body, init)
  - L is a regular (non-static) argument - one compiled kernel for ALL L values
  - No (L,) index array allocated (unlike lax.scan over jnp.arange(L))
  - XLA compiles a plain while-loop; compilation takes seconds not minutes
  - lax.scan over arange(L) caused 15-30 min XLA compile hangs because it
    materialized a 100k-element array and triggered full autotuning

Memory note
-----------
Disorder is generated on-the-fly at each fori_loop step via jax.random.fold_in,
NOT pre-allocated as (L, N) arrays. Pre-allocation would require
B × L × N × 8 bytes ≈ 100 GB for B=2000, L=100k, N=64 - far exceeding
GPU VRAM. With fold_in, peak memory per realization is O((2N)²) ≈ 256 KB.

Public API
----------
    make_tmm_fns(M, lattice, E, t)  -> (tmm_single, tmm_batched)

    tmm_batched(keys, L, W, p)      -> (B, 2N) float64 Lyapunov exponents
    lambda_M(gammas, M)             -> (mean, stderr) of Λ_M = ξ_M / M
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from src.config import ABSENT_ENERGY
from src.lattice import (
    make_transfer_matrix_fn,
    make_upper_left_apply_fn,
    make_upper_left_fn,
)


def mgs_qr(A: jnp.ndarray, reorthogonalize: bool = False) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Modified Gram-Schmidt QR with optional reorthogonalization.

    Works for both square ``(2N, 2N)`` matrices and tall thin matrices
    ``(2N, N)``.  The complex BCC transfer matrices are ill-conditioned because
    vacant sites have a large onsite energy.  Two passes against previous
    columns and the trailing block keep Q orthogonal to machine precision; one
    pass does not.
    """
    ncols = A.shape[1]
    n_passes = 2 if reorthogonalize else 1
    column_index = jnp.arange(ncols)

    def step(carry, j):
        V, Q = carry
        v = V[:, j]
        for _ in range(n_passes):
            previous = Q * (column_index < j)[None, :]
            v = v - previous @ (jnp.conj(previous).T @ v)
        norm = jnp.sqrt(jnp.dot(jnp.conj(v), v).real)
        q = v / jnp.where(norm > 0, norm, jnp.ones_like(norm))
        Q = Q.at[:, j].set(q)

        mask = column_index > j
        for _ in range(n_passes):
            dots = jnp.conj(q) @ V
            V = V - q[:, None] * (dots * mask)[None, :]
        return (V, Q), (q, norm)

    _, (Q_cols, diag_r) = jax.lax.scan(
        step, (A, jnp.zeros_like(A)), column_index
    )
    # Q_cols[j] is the j-th Q column stored as a row.
    return Q_cols.T, diag_r.astype(jnp.float64)


def classical_gs_qr(A: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Legacy one-pass classical Gram-Schmidt QR.

    Works for square and tall thin matrices.  Kept as the legacy archived-SC
    algorithm and as the fast production path for real matrices.  Complex
    matrices use reorthogonalized MGS instead.
    """
    ncols = A.shape[1]
    column_index = jnp.arange(ncols)

    def step(V, j):
        v = V[:, j]
        norm = jnp.sqrt(jnp.dot(jnp.conj(v), v).real)
        q = v / jnp.where(norm > 0, norm, jnp.ones_like(norm))
        dots = jnp.conj(q) @ V
        mask = column_index > j
        V = V - q[:, None] * (dots * mask)[None, :]
        return V, (q, norm)

    _, (Q_cols, diag_r) = jax.lax.scan(step, A, column_index)
    return Q_cols.T, diag_r.astype(jnp.float64)


def make_tmm_fns(
    M: int,
    lattice: str = "sc",
    E: float = 0.0,
    t: float = 1.0,
    qr_method: str = "auto",
    qr_interval: int = 1,
    burn_in: int = 0,
    absent_energy: float = ABSENT_ENERGY,
    positive_modes: bool = False,
    record_lengths: tuple[int, ...] | None = None,
    transfer_application: str = "dense",
    key_mode: str = "legacy",
    matched_max_width: int = 32,
):
    """
    Factory: create JIT-compiled TMM functions for given (M, lattice, E, t).

    qr_method="auto" selects the validated fast path for the matrix dtype.
    "classical", "mgs", and "householder" are available for numerical checks.

    If ``positive_modes=True``, propagate only the first N=M^2 columns of the
    QR factor (the positive Lyapunov modes).  Column-sequential Gram-Schmidt
    makes these columns independent of the trailing N negative-mode columns,
    so the last returned exponent (gamma_min) is identical to the full solver
    for the production ``auto``/``classical``/``mgs`` paths, while QR and
    transfer work are reduced by roughly a factor of four.  The transfer
    matrix is applied block-wise as ``A @ Q_top - Q_bottom``.  The returned
    arrays have shape ``(N,)`` / ``(B, N)`` instead of ``(2N,)`` / ``(B, 2N)``;
    the gamma_min index is N-1 in both representations.

    If ``record_lengths`` is given, the returned functions instead return
    ``(gamma_at_L, gamma_at_recorded_lengths)``.  The second array has shape
    ``(n_record, ncols)`` (or ``(B, n_record, ncols)`` for the batched function)
    and follows the order of ``record_lengths``.  One propagation to ``L`` is
    shared by all requested prefixes.  Temporary QR factorizations at non-QR
    boundaries reproduce the arithmetic of separate runs without changing the
    continuing QR schedule.  Every recorded length must exceed ``burn_in`` and
    not exceed the runtime ``L``.

    ``transfer_application="sparse"`` applies the upper-left transfer block
    with SC nearest-neighbor rolls or the analytic BCC Fourier eigenvalues
    instead of a dense matrix multiplication.  It is algebraically exact but
    not bitwise identical; it remains opt-in until benchmarked and validated.

    ``key_mode="matched"`` draws each slice's disorder and dilution fields on
    a fixed ``matched_max_width`` square and crops the leading ``M x M``
    region.  With matched realization keys this gives common random numbers
    across widths and parameter points while preserving each site's marginal
    distribution.  The default ``"legacy"`` path is unchanged.

    Returns
    -------
    tmm_single  : (key, L, W, p) -> (2N,) or (N,) Lyapunov exponents (descending)
    tmm_batched : (keys, L, W, p) -> (B, 2N) or (B, N) Lyapunov exponents
    """
    if qr_interval < 1 or qr_interval > 2:
        raise ValueError("qr_interval must be 1 or 2; larger intervals are numerically unsafe")
    if burn_in < 0:
        raise ValueError("burn_in must be nonnegative")
    if burn_in % qr_interval != 0:
        raise ValueError("burn_in must be a multiple of qr_interval")
    if record_lengths is not None:
        record_lengths = tuple(int(length) for length in record_lengths)
        if not record_lengths:
            raise ValueError("record_lengths must be nonempty")
        if len(set(record_lengths)) != len(record_lengths):
            raise ValueError("record_lengths must not contain duplicates")
        if record_lengths != tuple(sorted(record_lengths)):
            raise ValueError("record_lengths must be in strictly increasing order")
        if any(length <= burn_in for length in record_lengths):
            raise ValueError("recorded lengths must exceed burn_in")
    if transfer_application not in ("dense", "sparse"):
        raise ValueError("transfer_application must be 'dense' or 'sparse'")
    if key_mode not in ("legacy", "matched"):
        raise ValueError("key_mode must be 'legacy' or 'matched'")
    if matched_max_width < M:
        raise ValueError("matched_max_width must be at least M")

    N = M * M
    dim = 2 * N
    ncols = N if positive_modes else dim
    build_T = make_transfer_matrix_fn(M, lattice, E, t, absent_energy=absent_energy)
    build_A = (
        make_upper_left_fn(M, lattice, E, t, absent_energy=absent_energy)
        if positive_modes else None
    )
    build_A_apply = (
        make_upper_left_apply_fn(M, lattice, E, t, absent_energy=absent_energy)
        if transfer_application == "sparse" else None
    )

    # Probe the transfer matrix dtype once (at factory time, not inside JIT).
    # SC returns float64; untwisted BCC returns float64; twisted BCC is complex.
    # Q must match T's dtype so that T @ Q does not upcast the computation.
    _probe_dis  = jnp.zeros(N, dtype=jnp.float64)
    _probe_mask = jnp.ones(N, dtype=bool)
    _mat_dtype  = build_T(_probe_dis, _probe_mask).dtype   # float64 or complex128

    def _qr_cusolver(A: jnp.ndarray):
        """cuSOLVER QR (jnp.linalg.qr). Faster than MGS for dim > ~100 where
        BLAS3 compute exceeds the ~40 ms/call custom-call overhead."""
        Q, R = jnp.linalg.qr(A)
        # abs(diag(R)) is always non-negative; no sign fix needed since we
        # only use diag_r for log-norm accumulation.
        return Q, jnp.abs(jnp.diag(R)).astype(jnp.float64)

    # The default real-matrix path uses classical GS.  cuSOLVER/Householder QR
    # is available explicitly through qr_method="householder" for validation.
    if qr_method == "auto":
        if _mat_dtype == jnp.complex128:
            _orthogonalize = lambda A: mgs_qr(A, reorthogonalize=True)
        else:
            # The legacy classical GS path is validated against Householder QR
            # at L=10000 for SC dilution and is substantially faster than the
            # explicitly reorthogonalized variant on the real matrices.
            _orthogonalize = classical_gs_qr
    elif qr_method == "classical":
        _orthogonalize = classical_gs_qr
    elif qr_method == "mgs":
        _orthogonalize = lambda A: mgs_qr(A, reorthogonalize=False)
    elif qr_method == "householder":
        _orthogonalize = _qr_cusolver
    else:
        raise ValueError(f"Unknown qr_method: {qr_method}")

    def disorder_at(n, key_dis, key_dil, W, p):
        k_dis = jax.random.fold_in(key_dis, n)
        k_dil = jax.random.fold_in(key_dil, n)
        if key_mode == "matched":
            dis_field = jax.random.uniform(
                k_dis, (matched_max_width, matched_max_width),
                minval=-W / 2.0, maxval=W / 2.0,
            )
            mask_field = jax.random.uniform(
                k_dil, (matched_max_width, matched_max_width)
            ) < p
            return (
                dis_field[:M, :M].reshape(N),
                mask_field[:M, :M].reshape(N),
            )
        dis_slice = jax.random.uniform(k_dis, (N,), minval=-W / 2.0, maxval=W / 2.0)
        mask_slice = jax.random.uniform(k_dil, (N,)) < p
        return dis_slice, mask_slice

    def transfer_at(n, key_dis, key_dil, W, p):
        dis_slice, mask_slice = disorder_at(n, key_dis, key_dil, W, p)
        return build_T(dis_slice, mask_slice)

    def apply_slice(n, Q, key_dis, key_dil, W, p):
        if positive_modes or transfer_application == "sparse":
            dis_slice, mask_slice = disorder_at(n, key_dis, key_dil, W, p)
            Q_top = Q[:N, :]
            Q_bot = Q[N:, :]
            if transfer_application == "sparse":
                upper = build_A_apply(dis_slice, mask_slice, Q_top)
            else:
                A = build_A(dis_slice, mask_slice)
                upper = A @ Q_top
            return jnp.concatenate([upper - Q_bot, Q_top], axis=0)
        return transfer_at(n, key_dis, key_dil, W, p) @ Q

    def advance(n, Q, key_dis, key_dil, W, p):
        Q, diag_r = _orthogonalize(apply_slice(n, Q, key_dis, key_dil, W, p))
        return Q, diag_r

    def _tmm_core(key: jax.Array, L: int, W: float, p: float) -> jnp.ndarray:
        """
        Single TMM run. Returns all 2N Lyapunov exponents in descending order.

        Parameters
        ----------
        key : JAX PRNG key
        L   : bar length (number of slices); must be > 10/γ_min for convergence
        W   : disorder strength (on-site energies drawn from Uniform[-W/2, W/2])
        p   : site occupation probability (p=1.0 → no dilution)

        W and p are cast to JAX scalars so they are traced as dynamic (abstract)
        values rather than Python floats. Python floats are baked as compile-time
        constants into the XLA kernel; the disk cache then keyed on W alone would
        serve the same kernel for all p values in a dilution run (W=0 fixed, p
        varying), pinning Λ_M at the warmup-p value for all p.
        """
        W = jnp.float64(W)
        p = jnp.float64(p)
        key_dis, key_dil = jax.random.split(key)

        if positive_modes:
            # First N columns of the 2N identity: [I_N; 0].
            Q0 = jnp.zeros((dim, ncols), dtype=_mat_dtype)
            Q0 = Q0.at[:N, :].set(jnp.eye(N, dtype=_mat_dtype))
        else:
            Q0 = jnp.eye(dim, dtype=_mat_dtype)
        log_norms0 = jnp.zeros(ncols, dtype=jnp.float64)

        if qr_interval == 1:
            # fori_loop compiles as a plain while-loop; L is dynamic (not static),
            # so one kernel covers all bar lengths - no recompilation when L changes.
            def production(n, carry):
                Q, log_norms = carry
                Q, diag_r = advance(n, Q, key_dis, key_dil, W, p)
                return Q, log_norms + jnp.log(diag_r)

            if burn_in == 0:
                _, log_norms = jax.lax.fori_loop(0, L, production, (Q0, log_norms0))
            else:
                def warmup(n, Q):
                    Q, _ = advance(n, Q, key_dis, key_dil, W, p)
                    return Q

                Q_warm = jax.lax.fori_loop(0, burn_in, warmup, Q0)
                _, log_norms = jax.lax.fori_loop(
                    burn_in, L, production, (Q_warm, log_norms0)
                )
        else:
            # Experimental exact-arithmetic optimization: multiply qr_interval
            # transfer matrices before QR.  With qr_interval=2 and the 1e6 t
            # vacancy energy the intermediate product remains within float64
            # range.  Larger intervals are numerically unsafe and must not be
            # used without independent validation.
            n_blocks = L // qr_interval
            warm_blocks = burn_in // qr_interval

            def body_block(block, carry, record):
                Q, log_norms = carry
                product = Q
                for offset in range(qr_interval):
                    product = apply_slice(block * qr_interval + offset, product, key_dis, key_dil, W, p)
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
                    return apply_slice(n_blocks * qr_interval + offset, product, key_dis, key_dil, W, p)

                product = jax.lax.fori_loop(0, remainder, body_remainder, product)
                _, diag_r = _orthogonalize(product)
                return log_norms + jnp.log(diag_r)

            log_norms = jax.lax.cond(
                remainder > 0, finish_remainder, lambda _: log_norms, operand=None
            )

        gamma = log_norms / (L - burn_in)
        return jnp.sort(gamma)[::-1]

    if record_lengths is not None:
        lengths_array = jnp.asarray(record_lengths, dtype=jnp.int32)
        n_record = len(record_lengths)

        def _tmm_core_lengths(
            key: jax.Array, L: int, W: float, p: float
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            """Propagate once to L and record exact Lyapunov prefixes."""
            W = jnp.float64(W)
            p = jnp.float64(p)
            key_dis, key_dil = jax.random.split(key)

            if positive_modes:
                Q0 = jnp.zeros((dim, ncols), dtype=_mat_dtype)
                Q0 = Q0.at[:N, :].set(jnp.eye(N, dtype=_mat_dtype))
            else:
                Q0 = jnp.eye(dim, dtype=_mat_dtype)
            log_norms0 = jnp.zeros(ncols, dtype=jnp.float64)

            if qr_interval == 1:
                if burn_in == 0:
                    Q_warm = Q0
                else:
                    def warmup(n, Q):
                        Q, _ = advance(n, Q, key_dis, key_dil, W, p)
                        return Q

                    Q_warm = jax.lax.fori_loop(0, burn_in, warmup, Q0)
            else:
                warm_blocks = burn_in // qr_interval

                def warmup_block(block, Q):
                    product = Q
                    for offset in range(qr_interval):
                        product = apply_slice(
                            block * qr_interval + offset, product,
                            key_dis, key_dil, W, p,
                        )
                    Q, _ = _orthogonalize(product)
                    return Q

                Q_warm = jax.lax.fori_loop(0, warm_blocks, warmup_block, Q0)

            recorded0 = jnp.zeros((n_record, ncols), dtype=jnp.float64)
            carry0 = (Q_warm, log_norms0, Q_warm, jnp.int32(0), recorded0)

            def production(n, carry):
                Q, log_norms, product, record_index, recorded = carry
                product = apply_slice(n, product, key_dis, key_dil, W, p)
                at_boundary = ((n + 1) % qr_interval == 0)

                def boundary_step(_):
                    Q_new, diag_r = _orthogonalize(product)
                    return Q_new, log_norms + jnp.log(diag_r), Q_new

                def interior_step(_):
                    return Q, log_norms, product

                Q, log_norms, product = jax.lax.cond(
                    at_boundary, boundary_step, interior_step, operand=None
                )

                safe_index = jnp.minimum(record_index, n_record - 1)
                should_record = (
                    (record_index < n_record)
                    & (n + 1 == lengths_array[safe_index])
                )

                def record_step(_):
                    def boundary_record(_):
                        gamma = log_norms / (n + 1 - burn_in)
                        return jnp.sort(gamma)[::-1]

                    def interior_record(_):
                        # A separate run ending here would QR the partial
                        # product.  Do that only for recording; the continuing
                        # trajectory keeps its original QR schedule.
                        _, diag_r = _orthogonalize(product)
                        gamma = (log_norms + jnp.log(diag_r)) / (n + 1 - burn_in)
                        return jnp.sort(gamma)[::-1]

                    gamma_record = jax.lax.cond(
                        at_boundary, boundary_record, interior_record, operand=None
                    )
                    return (
                        recorded.at[safe_index].set(gamma_record),
                        record_index + 1,
                    )

                def no_record(_):
                    return recorded, record_index

                recorded, record_index = jax.lax.cond(
                    should_record, record_step, no_record, operand=None
                )
                return Q, log_norms, product, record_index, recorded

            _, log_norms, product, _, recorded = jax.lax.fori_loop(
                burn_in, L, production, carry0
            )
            remainder = L % qr_interval

            def finish_remainder(_):
                _, diag_r = _orthogonalize(product)
                return log_norms + jnp.log(diag_r)

            log_norms = jax.lax.cond(
                remainder > 0, finish_remainder,
                lambda _: log_norms, operand=None,
            )
            gamma = jnp.sort(log_norms / (L - burn_in))[::-1]
            return gamma, recorded

        tmm_single = jax.jit(_tmm_core_lengths)
        tmm_batched = jax.jit(
            jax.vmap(_tmm_core_lengths, in_axes=(0, None, None, None))
        )
        return tmm_single, tmm_batched

    # L is no longer static: fori_loop accepts a dynamic upper bound.
    # One compiled kernel handles any L value - no recompilation between
    # test runs (L=5k) and production runs (L=100k).
    tmm_single  = jax.jit(_tmm_core)
    tmm_batched = jax.jit(jax.vmap(_tmm_core, in_axes=(0, None, None, None)))

    return tmm_single, tmm_batched


def lambda_M(gammas: jnp.ndarray, M: int) -> tuple[float, float]:
    """
    Compute Λ_M = ξ_M / M from a batch of Lyapunov exponent arrays.

    Λ_M is the fundamental observable for FSS:
        Λ_M → ∞  in metallic phase   (ξ_M grows faster than M)
        Λ_M → 0  in insulating phase  (ξ_M saturates)
        Λ_M = const at critical point  (all M cross at p_q or W_c)

    Parameters
    ----------
    gammas : (B, 2N) or (B, N) float64 - Lyapunov exponents from tmm_batched,
             descending.  Positive-mode runs return (B, N); gamma_min is at
             index N-1 in both representations.
    M      : cross-section width

    Returns
    -------
    mean   : float - mean of Λ_M over B realizations
    stderr : float - standard error = std / sqrt(B)
    """
    N = M * M
    # The smallest positive Lyapunov exponent is at index N-1 (0-indexed).
    # By symplecticity of the transfer matrix, exponents come in ±γ pairs:
    # γ[0] ≥ ... ≥ γ[N-1] > 0 > γ[N] ≥ ... ≥ γ[2N-1]
    gamma_min = gammas[:, N - 1]  # shape (B,)
    xi_M      = 1.0 / gamma_min   # quasi-1D localization length
    lam       = xi_M / M

    mean   = float(jnp.mean(lam))
    stderr = float(jnp.std(lam) / jnp.sqrt(gammas.shape[0]))
    return mean, stderr
