"""Independent CPU checks on archived HDF5 (no JAX, no src/ imports)."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.fss_vp import fit_fss_vp


def load(path):
    with h5py.File(path, "r") as f:
        meta = dict(f["metadata"].attrs)
        x = np.asarray(meta["x_values"], dtype=float)
        Ms = [int(m) for m in meta["M_list"]]
        gam = {}
        for M in Ms:
            N = M * M
            gam[M] = np.stack([
                f[f"data/M_{M}/x_{i:04d}/gammas"][:] for i in range(len(x))
            ])  # (n_x, n_real, 2N)
    return meta, x, Ms, gam


def lam_arrays(gam, M):
    N = M * M
    g = gam[M][:, :, N - 1]
    l_mean_inv = (1.0 / (M * g)).mean(axis=1)
    e_mean_inv = (1.0 / (M * g)).std(axis=1, ddof=1) / np.sqrt(g.shape[1])
    l_inv_mean = 1.0 / (M * g.mean(axis=1))
    # delta-method error for 1/(M <gamma>)
    e_inv_mean = g.std(axis=1, ddof=1) / np.sqrt(g.shape[1]) / (M * g.mean(axis=1) ** 2)
    return l_mean_inv, e_mean_inv, l_inv_mean, e_inv_mean


def fit(Mflat, xflat, lam, err, xc_guess, y, order, boot=100, samples=None, fix_nu=None):
    from scipy.optimize import least_squares
    # optional nu constraint via tight bound
    res, det = fit_fss_vp(Mflat, xflat, lam, err, x_c_guess=xc_guess, nu_guess=1.57,
                          poly_order=order, n_boot=boot, y_irrel=y,
                          n_corrections=1, lambda_samples=samples, seed=20261227)
    return res, det


def crossings(x, Ms, gam, window=None):
    out = []
    for m1, m2 in zip(Ms[:-1], Ms[1:]):
        l1 = (1.0 / (m1 * gam[m1][:, :, m1*m1-1])).mean(axis=1)
        l2 = (1.0 / (m2 * gam[m2][:, :, m2*m2-1])).mean(axis=1)
        d = l1 - l2
        for i in range(len(x)-1):
            if d[i]*d[i+1] < 0:
                c = x[i] - d[i]*(x[i+1]-x[i])/(d[i+1]-d[i])
                if window is None or (window[0] <= c <= window[1]):
                    out.append((m1, m2, c))
    return out


if __name__ == "__main__":
    import sys
    for path in ["data/sc_benchmark.h5", "data/bcc_anderson_pilot.h5"]:
        meta, x, Ms, gam = load(path)
        print("\n===", path, "L=", meta["L"], "n_real=", meta["n_real"], "Ms=", Ms, "===")
        Mflat, xflat, l1, e1, l2, e2, samples = [], [], [], [], [], [], []
        for M in Ms:
            a, b, c, d = lam_arrays(gam, M)
            g = gam[M][:, :, M*M-1]
            s = 1.0/(M*g)
            print(f"  M={M}: max rel diff of estimators = {np.max(np.abs(a-c)/a):.3e}")
            pair = gam[M][:, :, M*M-1] + gam[M][:, :, M*M]
            print(f"        gamma_min pair: mean resid={pair.mean():.3e}, max|resid|={np.abs(pair).max():.3e}")
            Mflat += [M]*len(x); xflat += list(x); l1 += list(a); e1 += list(b)
            l2 += list(c); e2 += list(d); samples.append(s)
        Mflat, xflat = np.array(Mflat), np.array(xflat)
        l1, e1, l2, e2 = map(np.array, (l1, e1, l2, e2))
        samples = np.concatenate(samples)
        print("  crossings:", crossings(x, Ms, gam))
        if "benchmark" in path:
            win = (15.0, 18.5); xc = 16.5
        else:
            win = (20.3, 21.5); xc = 20.85
        keep = (xflat >= win[0]) & (xflat <= win[1])
        for name, lam, err in [("<1/(M g)>", l1, e1), ("1/(M <g>)", l2, e2)]:
            for y in ([1.12, 2.8, 3.5] if "benchmark" in path else [1.12, 2.8, 3.5]):
                for order in [2, 3, 4]:
                    r, _ = fit(Mflat[keep], xflat[keep], lam[keep], err[keep], xc, y, order, boot=0)
                    print(f"  {name:12s} y={y:4.2f} order={order}: x_c={r.x_c:.5f} nu={r.nu:.4f} chi2/dof={r.chi2_dof:.3f} b={r.b:.3f}")
