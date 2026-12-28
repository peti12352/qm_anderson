"""Independent NumPy TMM checks of the finite-V vacancy regulator (CPU only).

Reproduces src/lattice.py + src/tmm.py (classical GS QR) and an independent
NumPy Householder QR (np.linalg.qr) implementation, then scans Vabs.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def build_T(M, lattice, E, t, Vabs, dis, mask):
    N = M * M
    if lattice == "sc":
        eps = np.where(mask, dis, Vabs)
        H = np.diag(eps)
        for i in range(M):
            for j in range(M):
                idx = i * M + j
                right = i * M + (j + 1) % M
                down = ((i + 1) % M) * M + j
                H[idx, right] = H[right, idx] = -t * mask[idx] * mask[right]
                H[idx, down] = H[down, idx] = -t * mask[idx] * mask[down]
        A = (H - E * np.eye(N)) / t
        V_inv = None
    else:
        V = np.zeros((N, N))
        idx = np.arange(N)
        ix, iy = idx // M, idx % M
        for dx in (-1, 1):
            for dy in (-1, 1):
                V[idx, (ix + dx) % M * M + (iy + dy) % M] += -t
        V_inv = np.linalg.inv(V)
        H = np.diag(np.where(mask, dis, Vabs))
        A = V_inv @ (E * np.eye(N) - H)
    return np.block([[A, -np.eye(N)], [np.eye(N), np.zeros((N, N))]])


def cgs_qr(A):
    """One-pass classical Gram-Schmidt, matching src/tmm.py:classical_gs_qr."""
    dim = A.shape[0]
    V = A.copy()
    Q = np.zeros_like(A)
    diag_r = np.empty(dim)
    for j in range(dim):
        v = V[:, j]
        norm = np.sqrt(np.vdot(v, v).real)
        diag_r[j] = norm
        q = v / (norm if norm > 0 else 1.0)
        dots = np.conj(q) @ V
        V = V - q[:, None] * (dots * (np.arange(dim) > j))[None, :]
        Q[:, j] = q
    return Q, diag_r


def householder_qr(A):
    Q, R = np.linalg.qr(A)
    return Q, np.abs(np.diag(R))


def run(M, lattice, E, p, Vabs, L, n_real, qr_fn, seed=11):
    rng = np.random.default_rng(seed)
    N = M * M
    dim = 2 * N
    logs = np.zeros((n_real, dim))
    for r in range(n_real):
        Q = np.eye(dim)
        acc = np.zeros(dim)
        for n in range(L):
            dis = rng.uniform(-0.5, 0.5, N)
            mask = rng.random(N) < p
            T = build_T(M, lattice, E, 1.0, Vabs, dis, mask)
            Q, diag_r = qr_fn(T @ Q)
            acc += np.log(diag_r)
        logs[r] = acc / L
    gam = np.sort(logs, axis=1)[:, ::-1]
    return gam


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=6)
    ap.add_argument("--lattice", default="sc")
    ap.add_argument("--E", type=float, default=3.1)
    ap.add_argument("--p", type=float, default=0.505)
    ap.add_argument("--L", type=int, default=3000)
    ap.add_argument("--n-real", type=int, default=5)
    ap.add_argument("--qr", default="cgs", choices=["cgs", "householder"])
    ap.add_argument("--vabs", default="1e5,1e6,1e7,1e8,1e10,1e12")
    args = ap.parse_args()
    qr_fn = cgs_qr if args.qr == "cgs" else householder_qr
    N = args.M * args.M
    print(f"M={args.M} {args.lattice} E={args.E} p={args.p} L={args.L} n={args.n_real} qr={args.qr}")
    for v in [float(x) for x in args.vabs.split(",")]:
        gam = run(args.M, args.lattice, args.E, args.p, v, args.L, args.n_real, qr_fn)
        gm = gam[:, N - 1]
        gneg = gam[:, N]
        pair = gm + gneg
        lam = 1.0 / (args.M * gm)
        print(f"  Vabs={v:9.1e}  gamma_min={gm.mean():.9f} +/- {gm.std(ddof=1)/np.sqrt(len(gm)):.2e}"
              f"  gamma_N={gneg.mean():.9f}  pair_resid={pair.mean():.3e}"
              f"  max|pair|={np.max(np.abs(gam + gam[:, ::-1])):.3e}"
              f"  Lambda={lam.mean():.6f}  gamma[N-5:N+2]={np.round(gam[0, N-5:N+2], 4)}", flush=True)
