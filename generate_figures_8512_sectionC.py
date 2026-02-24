#!/usr/bin/env python3
"""
Generate Section C figures: microscopic Kitaev-chain validation.

This script produces three PDFs:
  - kitaev_splitting_vs_L.pdf
  - kitaev_conductance_compare.pdf
  - kitaev_fano_compare.pdf

The numerics use:
  1) A finite Kitaev chain in Nambu (BdG) form.
  2) Wide-band normal-lead coupling via the Mahaux-Weidenmuller formula
     for the 2x2 reflection matrix r(E).
  3) Microscopic Andreev probability A(E) = |r_he(E)|^2.
  4) Comparison with the boundary-Majorana effective model.

Only NumPy + Matplotlib are required.

Run:
    python generate_figures_8512_sectionC.py --out_dir .
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Core physics functions
# ---------------------------------------------------------------------------

def build_kitaev_bdg(L: int, t: float, Delta: float, mu: float) -> np.ndarray:
    """Build the 2L x 2L BdG Hamiltonian for the open Kitaev chain.

    Nambu basis: Psi = (c_1, ..., c_L, c_1^dag, ..., c_L^dag)^T.

    H_BdG = [[ h,    D ],
             [-D, -h^T ]]

    where h is the normal hopping matrix and D is the (antisymmetric)
    p-wave pairing matrix.
    """
    # Normal hopping block (L x L tridiagonal)
    h = np.diag(np.full(L, -mu)) + np.diag(np.full(L - 1, -t), 1) + np.diag(np.full(L - 1, -t), -1)

    # p-wave pairing block (L x L antisymmetric)
    D = np.diag(np.full(L - 1, Delta), 1) + np.diag(np.full(L - 1, -Delta), -1)

    # Assemble BdG
    H = np.block([[h, D], [-D, -h.T]])
    return H


def smallest_positive_bdg_eig(H: np.ndarray) -> float:
    """Return the smallest positive eigenvalue of a Hermitian BdG matrix."""
    evals = np.linalg.eigvalsh(H)
    pos = evals[evals > 1e-14]
    if len(pos) == 0:
        return 0.0
    return float(pos[0])


def compute_A_micro(Egrid: np.ndarray, H: np.ndarray, gamma: float) -> np.ndarray:
    """Compute the microscopic Andreev probability A(E) = |r_he(E)|^2
    using the Mahaux-Weidenmuller formula.

    r(E) = I_2 - 2i W^dag (E I - H_BdG + i W W^dag)^{-1} W

    W is 2L x 2 with W[0,0] = sqrt(gamma), W[L,1] = sqrt(gamma).
    Channels: (electron=0, hole=1).  A = |r[1,0]|^2.
    """
    N = H.shape[0]
    L = N // 2

    # Coupling matrix W (2L x 2)
    W = np.zeros((N, 2))
    W[0, 0] = np.sqrt(gamma)
    W[L, 1] = np.sqrt(gamma)

    # E-independent part: -H + i * Sigma  where Sigma = W W^dag
    # Sigma is diagonal with gamma at positions (0,0) and (L,L)
    base = -H.astype(complex)
    base[0, 0] += 1j * gamma
    base[L, L] += 1j * gamma

    I_N = np.eye(N)
    A = np.empty(len(Egrid))

    for i, E in enumerate(Egrid):
        M = base + E * I_N
        # Solve M X = W  for X (N x 2)
        X = np.linalg.solve(M, W)
        # r = I_2 - 2i W^\dagger X
        r = np.eye(2) - 2j * (W.conj().T @ X)
        A[i] = abs(r[1, 0]) ** 2

    return A


# ---------------------------------------------------------------------------
# Effective model and fitting
# ---------------------------------------------------------------------------

def A_effective(E: np.ndarray, Gamma: float, epsM: float) -> np.ndarray:
    """Boundary-Majorana effective-model Andreev probability."""
    E = np.asarray(E, dtype=float)
    if abs(epsM) < 1e-14:
        return Gamma**2 / (E**2 + Gamma**2)
    num = Gamma**2 * E**2
    denom = (E**2 - epsM**2) ** 2 + Gamma**2 * E**2
    return num / denom


def fit_Gamma_grid(
    Egrid: np.ndarray,
    A_data: np.ndarray,
    epsM: float,
    fit_Emax: float = 0.15,
    fit_weight_E: float = 0.05,
    Gamma_min: float = 0.001,
    Gamma_max: float = 1.0,
    nGamma: int = 2000,
) -> float:
    """One-parameter grid search for Gamma, holding epsM fixed.

    Fits over a low-energy window (E <= fit_Emax), with optional Gaussian
    weighting to emphasize the smallest energies.
    """
    mask = Egrid <= fit_Emax
    if mask.sum() < 5:
        mask = np.ones(len(Egrid), dtype=bool)
    E_fit = Egrid[mask, np.newaxis]          # (nE, 1)
    A_fit = A_data[mask, np.newaxis]         # (nE, 1)
    if fit_weight_E > 0.0:
        weights = np.exp(-(E_fit / fit_weight_E) ** 2)
    else:
        weights = 1.0

    Gamma_grid = np.linspace(Gamma_min, Gamma_max, nGamma)[np.newaxis, :]  # (1, nG)

    if abs(epsM) < 1e-14:
        A_eff = Gamma_grid**2 / (E_fit**2 + Gamma_grid**2)
    else:
        A_eff = (Gamma_grid**2 * E_fit**2) / (
            (E_fit**2 - epsM**2) ** 2 + Gamma_grid**2 * E_fit**2
        )

    residual = np.sum(weights * (A_fit - A_eff) ** 2, axis=0)
    idx = int(np.argmin(residual))
    return float(Gamma_grid[0, idx])


# ---------------------------------------------------------------------------
# Fano factor (same logic as Section B script)
# ---------------------------------------------------------------------------

def cumtrapz(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cumulative trapezoidal integral (same length as x)."""
    dx = np.diff(x)
    area = 0.5 * (y[1:] + y[:-1]) * dx
    return np.concatenate(([0.0], np.cumsum(area)))


def fano_from_A(Egrid: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Compute F(V) = 2 * int A(1-A) / int A  on the same grid."""
    Iint = cumtrapz(A, Egrid)
    Sint = cumtrapz(A * (1.0 - A), Egrid)
    F = 2.0 * Sint / np.maximum(Iint, 1e-18)
    F[0] = 0.0
    return F


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Generate Section C figures (microscopic Kitaev chain).")
    p.add_argument("--out_dir", type=str, default=".", help="Directory to write PDF figures into.")
    p.add_argument("--t", type=float, default=1.0, help="Hopping amplitude.")
    p.add_argument("--Delta", type=float, default=1.0, help="Pairing amplitude.")
    p.add_argument("--mu", type=float, default=1.8, help="Chemical potential.")
    p.add_argument("--gamma", type=float, default=0.15, help="Lead coupling energy.")
    p.add_argument("--L_short", type=int, default=40, help="Short chain length.")
    p.add_argument("--L_long", type=int, default=120, help="Long chain length.")
    p.add_argument("--Vmax", type=float, default=1.0, help="Maximum bias voltage.")
    p.add_argument("--nE", type=int, default=700, help="Number of energy grid points.")
    p.add_argument("--fit_Emax", type=float, default=0.15,
                   help="Maximum energy used in Gamma fit to effective model.")
    p.add_argument("--fit_weight_E", type=float, default=0.05,
                   help="Gaussian low-energy weight scale for Gamma fit; <=0 disables weighting.")
    p.add_argument("--Lmin", type=int, default=20, help="Min chain length for splitting scan.")
    p.add_argument("--Lmax", type=int, default=160, help="Max chain length for splitting scan.")
    p.add_argument("--Lstep", type=int, default=4, help="Step size for splitting scan.")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Parameters: t={args.t}, Delta={args.Delta}, mu={args.mu}, gamma={args.gamma}")
    print(f"  L_short={args.L_short}, L_long={args.L_long}, Vmax={args.Vmax}, nE={args.nE}")
    print(f"  Gamma fit: E <= {args.fit_Emax}, weight scale = {args.fit_weight_E}")
    print(f"  Splitting scan: L = {args.Lmin}..{args.Lmax}, step {args.Lstep}")
    print()

    # ---- Figure 1: Splitting vs L ----
    print("Computing splitting vs chain length ...")
    Ls = np.arange(args.Lmin, args.Lmax + 1, args.Lstep)
    splittings = np.array(
        [smallest_positive_bdg_eig(build_kitaev_bdg(L, args.t, args.Delta, args.mu)) for L in Ls]
    )

    # Fit exponential decay: epsM ~ C * exp(-L / xi)
    log_split = np.log(splittings + 1e-30)
    mask_fit = splittings > 1e-14
    if mask_fit.sum() >= 2:
        coeffs = np.polyfit(Ls[mask_fit], log_split[mask_fit], 1)
        xi_fit = -1.0 / coeffs[0]
        print(f"  Fitted localization length xi = {xi_fit:.2f} sites")
        xi_theory = 1.0 / np.log(2 * args.t / abs(args.mu))
        print(f"  Theory (t=Delta line): xi = 1/ln(2t/|mu|) = {xi_theory:.2f} sites")
    print()

    plt.figure()
    plt.semilogy(Ls, splittings, "o-", markersize=4, color="C0")
    plt.xlabel(r"Chain length $L$")
    plt.ylabel(r"$\varepsilon_M$")
    plt.title(r"Majorana splitting vs.\ chain length")
    plt.tight_layout()
    plt.savefig(out_dir / "kitaev_splitting_vs_L.pdf")
    plt.close()
    print("  Wrote kitaev_splitting_vs_L.pdf")

    # ---- Compute scattering for L_short and L_long ----
    Egrid = np.linspace(0.0, args.Vmax, args.nE)

    results = {}
    for label, L in [("short", args.L_short), ("long", args.L_long)]:
        print(f"Computing scattering for L={L} ...")
        H = build_kitaev_bdg(L, args.t, args.Delta, args.mu)
        epsM = smallest_positive_bdg_eig(H)
        A = compute_A_micro(Egrid, H, args.gamma)
        Gamma_fit = fit_Gamma_grid(
            Egrid, A, epsM, fit_Emax=args.fit_Emax, fit_weight_E=args.fit_weight_E
        )
        A_eff = A_effective(Egrid, Gamma_fit, epsM)
        F_micro = fano_from_A(Egrid, A)
        F_eff = fano_from_A(Egrid, A_eff)

        results[label] = dict(L=L, epsM=epsM, Gamma_fit=Gamma_fit,
                              A=A, A_eff=A_eff, F_micro=F_micro, F_eff=F_eff)
        print(f"  L={L}: epsM = {epsM:.6f}, Gamma_fit = {Gamma_fit:.6f}")
    print()

    # ---- Figure 2: Conductance comparison (full + low-energy panel) ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, color in [("short", "C0"), ("long", "C1")]:
        r = results[label]
        for ax in axes:
            ax.plot(Egrid, 2.0 * r["A"], color=color, linestyle="-",
                    label=rf"Micro $L={r['L']}$")
            ax.plot(Egrid, 2.0 * r["A_eff"], color=color, linestyle="--",
                    label=rf"Eff.\ $L={r['L']}$")
    axes[0].set_xlabel(r"$eV$ (units of $\Delta$)")
    axes[0].set_ylabel(r"$G/G_N$")
    axes[0].set_xlim(0, args.Vmax)
    axes[0].set_ylim(0, 2.05)
    axes[0].set_title("Full range")
    axes[1].set_xlabel(r"$eV$ (units of $\Delta$)")
    axes[1].set_ylabel(r"$G/G_N$")
    axes[1].set_xlim(0, max(0.2, args.fit_Emax))
    axes[1].set_ylim(0, 2.05)
    axes[1].set_title("Low energy")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "kitaev_conductance_compare.pdf")
    plt.close(fig)
    print("  Wrote kitaev_conductance_compare.pdf")

    # ---- Figure 3: Fano factor comparison (full + low-energy panel) ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, color in [("short", "C0"), ("long", "C1")]:
        r = results[label]
        for ax in axes:
            ax.plot(Egrid, r["F_micro"], color=color, linestyle="-",
                    label=rf"Micro $L={r['L']}$")
            ax.plot(Egrid, r["F_eff"], color=color, linestyle="--",
                    label=rf"Eff.\ $L={r['L']}$")
    axes[0].set_xlabel(r"$eV$ (units of $\Delta$)")
    axes[0].set_ylabel(r"$F(V)$")
    axes[0].set_xlim(0, args.Vmax)
    axes[0].set_ylim(0, 2.05)
    axes[0].set_title("Full range")
    axes[1].set_xlabel(r"$eV$ (units of $\Delta$)")
    axes[1].set_ylabel(r"$F(V)$")
    axes[1].set_xlim(0, max(0.2, args.fit_Emax))
    axes[1].set_ylim(0, 2.05)
    axes[1].set_title("Low energy")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "kitaev_fano_compare.pdf")
    plt.close(fig)
    print("  Wrote kitaev_fano_compare.pdf")

    # ---- Summary ----
    print()
    print("=" * 60)
    print("Section C parameters and fitted values:")
    print(f"  t = {args.t},  Delta = {args.Delta},  mu = {args.mu},  gamma = {args.gamma}")
    print(f"  fit_Emax = {args.fit_Emax},  fit_weight_E = {args.fit_weight_E}")
    for label in ["short", "long"]:
        r = results[label]
        print(f"  L = {r['L']:4d}:  epsM = {r['epsM']:.6f},  Gamma_fit = {r['Gamma_fit']:.6f}")
    print("=" * 60)
    print(f"\nWrote 3 PDFs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
