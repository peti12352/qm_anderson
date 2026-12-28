"""Publication-style crossing and collapse plots from a frozen VP-FSS fit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config  # noqa: F401
from src.fss_vp import fit_fss_vp
from src.io_utils import load_lambda_samples


def load_data(paths: list[Path], widths: list[int], window: tuple[float, float]) -> dict:
    rows = []
    for path in paths:
        data = load_lambda_samples(path)
        keep = np.isin(data["M"], widths) & (data["x"] >= window[0]) & (data["x"] <= window[1])
        samples = data["samples"]
        if isinstance(samples, np.ndarray):
            selected = samples[keep]
        else:
            selected = [s for s, k in zip(samples, keep) if k]
        for M, x, sample in zip(data["M"][keep], data["x"][keep], selected):
            rows.append((int(M), float(x), np.asarray(sample)))
    rows.sort(key=lambda row: (row[0], row[1]))
    return {"M": np.array([r[0] for r in rows]), "x": np.array([r[1] for r in rows]),
            "samples": [r[2] for r in rows]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--widths", required=True)
    parser.add_argument("--window", nargs=2, type=float, required=True)
    parser.add_argument("--guess", type=float, required=True)
    parser.add_argument("--nu-guess", type=float, default=1.57)
    parser.add_argument("--y", type=float, default=2.8)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--xlabel", default="Control parameter")
    parser.add_argument("--xc-label", default="x_c")
    parser.add_argument("--pc", type=float, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    widths = [int(m) for m in args.widths.split(",")]
    window = tuple(args.window)
    data = load_data(args.inputs, widths, window)
    samples = data["samples"]
    mean = np.array([s.mean() for s in samples])
    stderr = np.array([s.std(ddof=1) / np.sqrt(len(s)) for s in samples])
    result, details = fit_fss_vp(
        data["M"], data["x"], mean, stderr, x_c_guess=args.guess,
        nu_guess=args.nu_guess, poly_order=args.order, n_boot=args.bootstrap,
        x_range=window, y_irrel=args.y, n_corrections=1,
        lambda_samples=samples, seed=20261227,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "inputs": [str(p) for p in args.inputs], "widths": widths, "window": window,
        "x_c": float(result.x_c), "x_c_err": float(result.x_c_err),
        "nu": float(result.nu), "nu_err": float(result.nu_err),
        "y": args.y, "poly_order": args.order, "chi2_dof": float(result.chi2_dof),
        "b": float(result.b), "b_err": float(result.b_err),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(widths)))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for color, M in zip(colors, widths):
        mask = data["M"] == M
        order = np.argsort(data["x"][mask])
        ax.errorbar(data["x"][mask][order], mean[mask][order], yerr=stderr[mask][order],
                    fmt="o-", color=color, label=f"M={M}", capsize=3)
    ax.axvline(result.x_c, color="black", linestyle="--", label=f"${args.xc_label}={result.x_c:.5f}$")
    if args.pc is not None:
        ax.axvline(args.pc, color="gray", linestyle=":", label=f"$p_c={args.pc:.5f}$")
    ax.set_xlabel(args.xlabel)
    ax.set_ylabel(r"$\Lambda_M=\langle 1/(M\gamma_{\min})\rangle$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=300)
    fig.savefig(args.output.with_suffix(".pdf"))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    all_u = []
    for color, M in zip(colors, widths):
        mask = data["M"] == M
        u = M ** (1 / result.nu) * (data["x"][mask] - result.x_c) / result.x_c
        all_u.extend(u)
        corrected = mean[mask] - result.b * M ** (-result.y_irrel)
        axes[0].errorbar(u, mean[mask], yerr=stderr[mask], fmt="o", color=color, label=f"M={M}")
        axes[1].errorbar(u, corrected, yerr=stderr[mask], fmt="o", color=color, label=f"M={M}")
    u_dense = np.linspace(min(all_u), max(all_u), 300)
    f_dense = sum(c * u_dense ** k for k, c in enumerate(result.coeffs))
    for ax in axes:
        ax.plot(u_dense, f_dense, "k-", linewidth=1)
        ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_xlabel(r"$M^{1/\nu}(x-x_c)/x_c$")
        ax.legend()
    axes[0].set_title("Raw data")
    axes[1].set_title(r"After subtracting $bM^{-y}$")
    axes[0].set_ylabel(r"$\Lambda_M$")
    fig.tight_layout()
    fig.savefig(args.output.with_name(args.output.stem + "_collapse.png"), dpi=300)
    fig.savefig(args.output.with_name(args.output.stem + "_collapse.pdf"))
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
