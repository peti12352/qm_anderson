"""High-precision check of the finite vacancy-energy approximation.

Uses extended-precision reorthogonalized Gram-Schmidt on a small SC bar.
This is slow but independent of the GPU float64 solver.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
import jax

from src.tmm import make_tmm_fns


def transfer_matrix_longdouble(M: int, disorder: np.ndarray, mask: np.ndarray,
                               E: float, vacancy: float) -> np.ndarray:
    n = M * M
    dtype = np.longdouble
    hop = np.zeros((n, n), dtype=dtype)
    for i in range(M):
        for j in range(M):
            a = i * M + j
            for b in (i * M + (j + 1) % M, ((i + 1) % M) * M + j):
                hop[a, b] -= 1
                hop[b, a] -= 1
    occupied = mask.astype(dtype)
    eps = np.where(mask, disorder.astype(dtype), dtype(vacancy))
    h = np.diag(eps) + hop * np.outer(occupied, occupied)
    eye = np.eye(n, dtype=dtype)
    zero = np.zeros((n, n), dtype=dtype)
    return np.block([[(h - dtype(E) * eye), -eye], [eye, zero]])


def mgs_longdouble(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dim = a.shape[0]
    vmat = a.copy()
    qmat = np.zeros_like(a)
    diag = np.zeros(dim, dtype=np.longdouble)
    for j in range(dim):
        v = vmat[:, j].copy()
        for _ in range(2):
            for i in range(j):
                qi = qmat[:, i]
                v -= qi * np.dot(qi, v)
        norm = np.sqrt(np.dot(v, v))
        q = v / norm
        qmat[:, j] = q
        diag[j] = norm
        for i in range(j + 1, dim):
            vmat[:, i] -= q * np.dot(q, vmat[:, i])
    return qmat, diag


def run(M: int, L: int, E: float, p: float, vacancy: float, seed: int) -> float:
    key_dis, key_dil = jax.random.split(jax.random.PRNGKey(seed))
    n = M * M
    q = np.eye(2 * n, dtype=np.longdouble)
    logs = np.zeros(2 * n, dtype=np.longdouble)
    for step in range(L):
        dis = np.asarray(jax.random.uniform(jax.random.fold_in(key_dis, step), (n,),
                                            minval=0.0, maxval=0.0), dtype=np.longdouble)
        mask = np.asarray(jax.random.uniform(jax.random.fold_in(key_dil, step), (n,)) < p)
        t = transfer_matrix_longdouble(M, dis, mask, E, vacancy)
        q, diag = mgs_longdouble(t @ q)
        logs += np.log(diag)
    gamma = np.sort(logs / L)[::-1]
    return float(gamma[n - 1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=2)
    parser.add_argument("--L", type=int, default=300)
    parser.add_argument("--E", type=float, default=3.1)
    parser.add_argument("--p", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--vacancies", default="1e3,1e4,1e5,1e6,1e7,1e8")
    args = parser.parse_args()
    values = [float(v) for v in args.vacancies.split(",")]
    for vacancy in values:
        gamma = run(args.M, args.L, args.E, args.p, vacancy, args.seed)
        print(f"Vabsent={vacancy:.0e} gamma_min={gamma:.12f}", flush=True)
    for vacancy in values:
        single, _ = make_tmm_fns(args.M, "sc", E=args.E, absent_energy=vacancy)
        gamma = float(
            single(jax.random.PRNGKey(args.seed), args.L, 0.0, args.p)[args.M * args.M - 1]
        )
        print(f"JAX float64 Vabsent={vacancy:.0e} gamma_min={gamma:.12f}", flush=True)


if __name__ == "__main__":
    main()
