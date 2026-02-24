#!/usr/bin/env python3
"""
Generate the figures used in 8512_project_notes_with_sectionB.tex

This script reproduces:
  - btk_conductance.pdf
  - btk_fano.pdf
  - majorana_conductance.pdf
  - majorana_fano.pdf

The numerics follow Section B:
  1) Evaluate the Andreev probability A(E) on a grid
  2) Compute I(V) ~ ∫_0^{eV} A(E) dE and S(V) ~ ∫_0^{eV} A(E)(1-A(E)) dE
     using a composite trapezoidal rule
  3) Form the Fano factor F(V) = 2 * (∫A(1-A))/(∫A)

Only NumPy + Matplotlib are required.

Run:
    python generate_figures_8512.py --out_dir .

"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def cumtrapz(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cumulative trapezoidal integral with same length as x (integral from x[0] to x[i])."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.shape != x.shape:
        raise ValueError("y and x must have same shape")
    dx = np.diff(x)
    area = 0.5 * (y[1:] + y[:-1]) * dx
    return np.concatenate(([0.0], np.cumsum(area)))


def A_btk(E: np.ndarray, Z: float, Delta: float = 1.0) -> np.ndarray:
    """BTK subgap Andreev probability (Eq. (A_BTK) in the notes), valid for |E|<=Delta."""
    E = np.asarray(E, dtype=float)
    denom = E**2 + (Delta**2 - E**2) * (1.0 + 2.0 * Z**2)**2
    return (Delta**2) / denom


def A_majorana(E: np.ndarray, Gamma: float, epsM: float = 0.0) -> np.ndarray:
    """Boundary-Majorana effective-model A(E) (Eqs. (majorana_A0) and (majorana_A_split))."""
    E = np.asarray(E, dtype=float)
    if epsM == 0.0:
        return (Gamma**2) / (E**2 + Gamma**2)
    num = (Gamma**2) * (E**2)
    denom = (E**2 - epsM**2)**2 + (Gamma**2) * (E**2)
    return num / denom


def compute_F_from_A(Egrid: np.ndarray, Avals: np.ndarray, eps: float = 1e-18) -> np.ndarray:
    """
    Compute F(V) on the same grid as Egrid, using
        F(V) = 2 * (∫_0^{eV} A(1-A) dE) / (∫_0^{eV} A dE).
    The overall e,h factors cancel.
    """
    Iint = cumtrapz(Avals, Egrid)
    Sint = cumtrapz(Avals * (1.0 - Avals), Egrid)
    F = 2.0 * Sint / np.maximum(Iint, eps)
    F[0] = 0.0
    return F


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, default=".", help="Directory to write PDF figures into.")
    p.add_argument("--Delta", type=float, default=1.0, help="Gap used for BTK energy unit.")
    p.add_argument("--nE_btk", type=int, default=4000, help="Energy grid points for BTK integrals.")
    p.add_argument("--Z", type=float, nargs="*", default=[0.0, 0.5, 1.0, 2.0, 5.0],
                   help="Barrier strengths for BTK curves.")
    p.add_argument("--Gamma", type=float, default=0.15, help="Broadening Gamma for Majorana effective model.")
    p.add_argument("--epsM", type=float, nargs="*", default=[0.0, 0.05, 0.10, 0.20],
                   help="Majorana splitting values for curves.")
    p.add_argument("--Vmax_majorana", type=float, default=1.0, help="Max bias for Majorana plots (in Delta=1 units).")
    p.add_argument("--nE_majorana", type=int, default=8000, help="Energy grid points for Majorana integrals.")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- BTK figures ----
    E = np.linspace(0.0, args.Delta, args.nE_btk)
    V = E.copy()  # e=1 units

    # Conductance: G/GN = 2 A(eV)
    plt.figure()
    for Z in args.Z:
        A = A_btk(E, Z=Z, Delta=args.Delta)
        plt.plot(V / args.Delta, 2.0 * A, label=f"Z={Z:g}")
    plt.xlabel(r"$eV/\Delta$")
    plt.ylabel(r"$G/G_N$")
    plt.xlim(0, 1.0)
    plt.ylim(0, 2.05)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "btk_conductance.pdf")
    plt.close()

    # Fano factor from quadrature
    plt.figure()
    for Z in args.Z:
        A = A_btk(E, Z=Z, Delta=args.Delta)
        F = compute_F_from_A(E, A)
        plt.plot(V / args.Delta, F, label=f"Z={Z:g}")
    plt.xlabel(r"$eV/\Delta$")
    plt.ylabel(r"$F$")
    plt.xlim(0, 1.0)
    plt.ylim(0, 2.05)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "btk_fano.pdf")
    plt.close()

    # ---- Majorana effective-model figures ----
    E2 = np.linspace(0.0, args.Vmax_majorana, args.nE_majorana)
    V2 = E2.copy()

    plt.figure()
    for epsM in args.epsM:
        A = A_majorana(E2, Gamma=args.Gamma, epsM=epsM)
        plt.plot(V2, 2.0 * A, label=rf"$\varepsilon_M={epsM:g}$")
    plt.xlabel(r"$eV$ (units where $\Delta=1$)")
    plt.ylabel(r"$G/G_N$")
    plt.xlim(0, args.Vmax_majorana)
    plt.ylim(0, 2.05)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "majorana_conductance.pdf")
    plt.close()

    plt.figure()
    for epsM in args.epsM:
        A = A_majorana(E2, Gamma=args.Gamma, epsM=epsM)
        F = compute_F_from_A(E2, A)
        plt.plot(V2, F, label=rf"$\varepsilon_M={epsM:g}$")
    plt.xlabel(r"$eV$ (units where $\Delta=1$)")
    plt.ylabel(r"$F$")
    plt.xlim(0, args.Vmax_majorana)
    plt.ylim(0, 2.05)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_dir / "majorana_fano.pdf")
    plt.close()

    print("Wrote PDFs to:", out_dir.resolve())


if __name__ == "__main__":
    main()
