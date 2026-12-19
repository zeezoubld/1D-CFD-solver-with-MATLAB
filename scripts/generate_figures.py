"""
Generate publication-quality benchmark and diagnostic figures for the
1D Convection-Diffusion Finite Volume Solver (MATLAB).

The numerical schemes implemented below match schemes/*.m identically
(exact algebraic equivalence) and reproduce all plots in assets/.

Usage:
    python scripts/generate_figures.py
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Exact analytical solution and FVM schemes (mirroring schemes/*.m)
# ---------------------------------------------------------------------------

def analytical_solution(x, L, Pe_L, phi0, phiL):
    x = np.asarray(x, dtype=float)
    xi = x / L
    if abs(Pe_L) < 1e-12:
        return phi0 + (phiL - phi0) * xi
    if Pe_L > 0:
        exp_neg = np.exp(-Pe_L)
        return phi0 + (phiL - phi0) * (np.exp(Pe_L * (xi - 1.0)) - exp_neg) / (1.0 - exp_neg)
    return phi0 + (phiL - phi0) * (np.exp(Pe_L * xi) - 1.0) / (np.exp(Pe_L) - 1.0)


def solve_uds(n, D, F, phi0, phiL):
    bw = 2.0 * D + max(F, 0.0)
    be = 2.0 * D + max(-F, 0.0)
    if n == 1:
        return np.array([(bw * phi0 + be * phiL) / (bw + be)])
    a = np.zeros((n, n))
    b = np.zeros(n)
    aW = D + max(F, 0.0)
    aE = D + max(-F, 0.0)
    aP = aW + aE
    a[0, 0], a[0, 1], b[0] = aE + bw, -aE, bw * phi0
    for i in range(1, n - 1):
        a[i, i - 1], a[i, i], a[i, i + 1] = -aW, aP, -aE
    a[n - 1, n - 2], a[n - 1, n - 1], b[n - 1] = -aW, aW + be, be * phiL
    return np.linalg.solve(a, b)


def solve_cds(n, D, F, phi0, phiL):
    bw = 2.0 * D + F
    be = 2.0 * D - F
    if n == 1:
        return np.array([(bw * phi0 + be * phiL) / (4.0 * D)])
    a = np.zeros((n, n))
    b = np.zeros(n)
    aW = D + 0.5 * F
    aE = D - 0.5 * F
    aP = aW + aE
    a[0, 0], a[0, 1], b[0] = aE + bw, -aE, bw * phi0
    for i in range(1, n - 1):
        a[i, i - 1], a[i, i], a[i, i + 1] = -aW, aP, -aE
    a[n - 1, n - 2], a[n - 1, n - 1], b[n - 1] = -aW, aW + be, be * phiL
    return np.linalg.solve(a, b)


def solve_hybrid(n, D, F, phi0, phiL):
    bw = 2.0 * D + max(F, 0.0)
    be = 2.0 * D + max(-F, 0.0)
    if n == 1:
        return np.array([(bw * phi0 + be * phiL) / (bw + be)])
    a = np.zeros((n, n))
    b = np.zeros(n)
    aW = max(F, D + 0.5 * F, 0.0)
    aE = max(-F, D - 0.5 * F, 0.0)
    aP = aW + aE
    a[0, 0], a[0, 1], b[0] = aE + bw, -aE, bw * phi0
    for i in range(1, n - 1):
        a[i, i - 1], a[i, i], a[i, i + 1] = -aW, aP, -aE
    a[n - 1, n - 2], a[n - 1, n - 1], b[n - 1] = -aW, aW + be, be * phiL
    return np.linalg.solve(a, b)


def solve_powerlaw(n, D, F, phi0, phiL):
    Pe_b = F / (2.0 * D)
    A_b = max((1.0 - 0.1 * abs(Pe_b)) ** 5, 0.0)
    bw = 2.0 * D * A_b + max(F, 0.0)
    be = 2.0 * D * A_b + max(-F, 0.0)
    if n == 1:
        return np.array([(bw * phi0 + be * phiL) / (bw + be)])
    a = np.zeros((n, n))
    b = np.zeros(n)
    Pe = F / D
    A = max((1.0 - 0.1 * abs(Pe)) ** 5, 0.0)
    aW = D * A + max(F, 0.0)
    aE = D * A + max(-F, 0.0)
    aP = aW + aE
    a[0, 0], a[0, 1], b[0] = aE + bw, -aE, bw * phi0
    for i in range(1, n - 1):
        a[i, i - 1], a[i, i], a[i, i + 1] = -aW, aP, -aE
    a[n - 1, n - 2], a[n - 1, n - 1], b[n - 1] = -aW, aW + be, be * phiL
    return np.linalg.solve(a, b)


def solve_quick(n, D, F, phi0, phiL):
    if n < 3:
        raise ValueError("QUICK requires n >= 3 cells.")
    if F < 0:
        return solve_quick(n, D, -F, phiL, phi0)[::-1]
    a = np.zeros((n, n))
    b = np.zeros(n)
    a[0, 0] = 4.0 * D + F
    a[0, 1] = -(4.0 * D / 3.0 - F / 3.0)
    b[0] = (8.0 * D / 3.0 + 4.0 * F / 3.0) * phi0

    a[1, 0] = -(D + 9.0 * F / 8.0)
    a[1, 1] = 2.0 * D + 5.0 * F / 12.0
    a[1, 2] = -(D - 3.0 * F / 8.0)
    b[1] = -(F / 3.0) * phi0

    aW = D + 7.0 * F / 8.0
    aE = D - 3.0 * F / 8.0
    aWW = -F / 8.0
    aP = 2.0 * D + 3.0 * F / 8.0
    for i in range(2, n - 1):
        a[i, i - 2], a[i, i - 1], a[i, i], a[i, i + 1] = -aWW, -aW, aP, -aE

    a[n - 1, n - 3] = F / 8.0
    a[n - 1, n - 2] = -(4.0 * D / 3.0 + 3.0 * F / 4.0)
    a[n - 1, n - 1] = 4.0 * D - 3.0 * F / 8.0
    b[n - 1] = (8.0 * D / 3.0 - F) * phiL
    return np.linalg.solve(a, b)


# ---------------------------------------------------------------------------
# Styling helpers
# ---------------------------------------------------------------------------

SCHEMES = [
    ("UDS",       solve_uds,      "#D55E00", "o", 5.5),
    ("CDS",       solve_cds,      "#0072B2", "s", 5.5),
    ("Hybrid",    solve_hybrid,   "#009E73", "^", 6.0),
    ("Power-Law", solve_powerlaw, "#CC79A7", "D", 5.2),
    ("QUICK",     solve_quick,    "#E69F00", "X", 6.2),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.0,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#CBD5E1",
    "legend.framealpha": 0.95,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "-",
    "grid.linewidth": 0.8,
})


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", alpha=0.85)
    ax.set_axisbelow(True)


def main():
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Benchmark problem parameters (Pe_L = 25)
    L, rho, u, gamma, phi0, phiL = 1.0, 1.0, 2.5, 0.1, 1.0, 0.0
    F = rho * u
    Pe_L = rho * u * L / gamma
    xa = np.linspace(0.0, L, 1000)
    phi_exact_a = analytical_solution(xa, L, Pe_L, phi0, phiL)

    # Verify V&M Example 5.2 exact node-5 value for tests/verify_schemes.m
    uds5 = solve_uds(5, 0.5, 2.5, 1.0, 0.0)
    print(f"V&M Ex 5.2 UDS(5) node 5 = {uds5[4]:.10f}, 5/7 = {5/7:.10f}, diff = {abs(uds5[4] - 5/7):.3e}")

    # =======================================================================
    # Figure 1: Scheme Comparison at N = 20 (Full Domain + Boundary Layer Zoom)
    # =======================================================================
    n20 = 20
    dx20 = L / n20
    xc20 = np.linspace(dx20 / 2.0, L - dx20 / 2.0, n20)
    D20 = gamma / dx20
    sols20 = {name: fn(n20, D20, F, phi0, phiL) for name, fn, _, _, _ in SCHEMES}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0), dpi=240)
    fig.patch.set_facecolor("white")

    for ax, zoomed in [(ax1, False), (ax2, True)]:
        ax.plot(xa, phi_exact_a, color="#0F172A", linestyle="--", linewidth=2.2,
                label="Analytical", zorder=10)
        for name, _, color, marker, ms in SCHEMES:
            ax.plot(xc20, sols20[name], color=color, marker=marker, markersize=ms,
                    linewidth=1.6, markeredgecolor="white", markeredgewidth=0.6,
                    label=name, zorder=5)
        style_axes(ax)
        ax.set_xlabel("Position $x$ [m]")
        ax.set_ylabel(r"Transported Scalar $\phi$")
        if not zoomed:
            ax.set_title(r"Full Domain Profile ($N = 20,\;\mathrm{Pe} = 1.25$)")
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.05, 1.08)
            ax.axvspan(0.65, 1.02, color="#F1F5F9", alpha=0.8, zorder=0)
            ax.text(0.835, 0.05, "Zoomed\nregion", ha="center", va="bottom",
                    fontsize=8.5, color="#475569", style="italic")
            ax.legend(loc="lower left", fontsize=9.5)
        else:
            ax.set_title(r"Boundary-Layer Zoom ($x \in [0.65, 1.00]$)")
            ax.set_xlim(0.65, 1.01)
            ax.set_ylim(-0.02, 1.04)
            ax.legend(loc="lower left", fontsize=9.5)

    fig.suptitle(r"1D Steady Convection–Diffusion: Discretization Scheme Comparison ($\mathrm{Pe}_L = 25$)",
                 fontsize=13.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "scheme_comparison_N20.png", dpi=240)
    plt.close(fig)

    # =======================================================================
    # Figure 2: High-Peclet Stability Demonstration (Pe = 5.0 and Pe = 2.5)
    # =======================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4), dpi=240)
    fig.patch.set_facecolor("white")

    configs = [
        (axes[0], 5,  r"$N = 5,\;\mathrm{Pe} = 5.0$  ($\mathrm{Pe} > 8/3 > 2$)", (-0.05, 2.75)),
        (axes[1], 10, r"$N = 10,\;\mathrm{Pe} = 2.5$  ($2 < \mathrm{Pe} < 8/3$)", (-0.05, 1.42)),
    ]

    for idx_ax, (ax, n_val, subtitle, ylim) in enumerate(configs):
        dx = L / n_val
        xc = np.linspace(dx / 2.0, L - dx / 2.0, n_val)
        D = gamma / dx

        ax.axhspan(0.0, 1.0, color="#ECFDF5", alpha=0.55, zorder=0, label="Physical bounds [0, 1]")
        ax.axhline(1.0, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
        ax.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)

        ax.plot(xa, phi_exact_a, color="#0F172A", linestyle="--", linewidth=2.2,
                label="Analytical", zorder=10)
        for name, fn, color, marker, ms in SCHEMES:
            phi = fn(n_val, D, F, phi0, phiL)
            ax.plot(xc, phi, color=color, marker=marker, markersize=ms + 0.5,
                    linewidth=1.6, markeredgecolor="white", markeredgewidth=0.6,
                    label=name, zorder=5)

        style_axes(ax)
        ax.set_title(subtitle)
        ax.set_xlabel("Position $x$ [m]")
        ax.set_ylabel(r"Transported Scalar $\phi$")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(*ylim)

    axes[0].annotate("CDS oscillates wildly\n($\\phi_5 = 2.46$)", xy=(0.89, 2.4644), xytext=(0.28, 2.28),
                     arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.3),
                     fontsize=9.2, color="#0072B2", fontweight="bold")
    axes[0].annotate("QUICK overshoots\n($\\phi_5 = 1.76$)", xy=(0.89, 1.7618), xytext=(0.28, 1.66),
                     arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.3),
                     fontsize=9.2, color="#B45309", fontweight="bold")
    axes[0].text(0.04, 0.28, "UDS, Hybrid & Power-Law\nstay strictly bounded in [0, 1]",
                 fontsize=8.8, color="#047857", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#A7F3D0", alpha=0.95))

    axes[1].annotate("CDS still overshoots ($\\phi_{10} = 1.25$)\nwhile QUICK stays bounded ($\\mathrm{Pe} < 8/3$)",
                     xy=(0.94, 1.25), xytext=(0.06, 1.19),
                     arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.3),
                     fontsize=9.1, color="#0072B2", fontweight="bold")
    axes[1].text(0.06, 0.25, "Power-Law matches exact profile\nwithin $L_2 = 1.5 \\times 10^{-3}$ on 10 cells",
                 fontsize=8.8, color="#86198F", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#F5D0FE", alpha=0.95))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925),
               ncol=7, fontsize=9.0, columnspacing=1.1, handletextpad=0.5)
    fig.suptitle(r"High-Peclet Boundedness & Stability Regimes ($\mathrm{Pe}_L = 25$)",
                 fontsize=13.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(out_dir / "peclet_instability.png", dpi=240)
    plt.close(fig)

    # =======================================================================
    # Figure 3: Grid Convergence Study (L2 and L-infinity Norms)
    # =======================================================================
    N_values = np.array([10, 20, 40, 80, 160])
    L2_err = {name: [] for name, *_ in SCHEMES}
    Linf_err = {name: [] for name, *_ in SCHEMES}

    for n_val in N_values:
        dx = L / n_val
        xc = np.linspace(dx / 2.0, L - dx / 2.0, n_val)
        D = gamma / dx
        ex = analytical_solution(xc, L, Pe_L, phi0, phiL)
        for name, fn, *_ in SCHEMES:
            phi = fn(int(n_val), D, F, phi0, phiL)
            diff = phi - ex
            L2_err[name].append(np.sqrt(np.mean(diff ** 2)))
            Linf_err[name].append(np.max(np.abs(diff)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.1), dpi=240)
    fig.patch.set_facecolor("white")

    for ax, err_dict, ylabel, title, r1_c, r2_c in [
        (ax1, L2_err,   r"$L_2$ Error",         r"Grid Convergence ($L_2$ Norm)",        0.38, 0.28),
        (ax2, Linf_err, r"$L_\infty$ Error",    r"Grid Convergence ($L_\infty$ Norm)",   1.45, 1.15),
    ]:
        for name, _, color, marker, ms in SCHEMES:
            ax.loglog(N_values, err_dict[name], color=color, marker=marker, markersize=ms + 0.5,
                      linewidth=1.8, markeredgecolor="white", markeredgewidth=0.6, label=name)

        # Reference slopes
        ref1 = r1_c * (N_values / N_values[0]) ** (-1.0)
        ref2 = r2_c * (N_values / N_values[0]) ** (-2.0)
        ax.loglog(N_values, ref1, color="#64748B", linestyle=":", linewidth=1.4, label=r"$O(\Delta x)$ (1st order)")
        ax.loglog(N_values, ref2, color="#334155", linestyle="-.", linewidth=1.3, label=r"$O(\Delta x^2)$ (2nd order)")

        style_axes(ax)
        ax.grid(True, which="minor", alpha=0.35, linestyle=":")
        ax.set_xticks(N_values)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel("Number of Cells $N$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="lower left", fontsize=8.8, ncol=2)

    fig.suptitle(r"Mesh Refinement & Observed Convergence Rates ($N = 10 \dots 160,\;\mathrm{Pe}_L = 25$)",
                 fontsize=13.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "grid_convergence.png", dpi=240)
    plt.close(fig)

    # =======================================================================
    # Figure 4: Pointwise Error Distribution & Patankar Weighting Function A(|Pe|)
    # =======================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0), dpi=240)
    fig.patch.set_facecolor("white")

    # Left: Pointwise absolute error at N = 20
    ex20 = analytical_solution(xc20, L, Pe_L, phi0, phiL)
    for name, _, color, marker, ms in SCHEMES:
        pt_err = np.maximum(np.abs(sols20[name] - ex20), 1e-16)
        ax1.semilogy(xc20, pt_err, color=color, marker=marker, markersize=ms,
                     linewidth=1.6, markeredgecolor="white", markeredgewidth=0.5, label=name)
    style_axes(ax1)
    ax1.grid(True, which="minor", alpha=0.3, linestyle=":")
    ax1.set_xlabel("Position $x$ [m]")
    ax1.set_ylabel(r"Pointwise Error $|\phi_{\mathrm{num}} - \phi_{\mathrm{exact}}|$")
    ax1.set_title(r"Spatial Error Distribution ($N = 20,\;\mathrm{Pe} = 1.25$)")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(1e-7, 1.0)
    ax1.legend(loc="upper left", fontsize=9.0)

    # Right: Patankar's diffusion weighting function A(|Pe|)
    pe = np.linspace(1e-6, 12.0, 600)
    A_exact = pe / (np.exp(pe) - 1.0)
    A_power = np.maximum((1.0 - 0.1 * pe) ** 5, 0.0)
    A_hybrid = np.maximum(1.0 - 0.5 * pe, 0.0)
    A_cds = 1.0 - 0.5 * pe
    A_uds = np.ones_like(pe)

    ax2.axhspan(-0.6, 0.0, color="#FEF2F2", alpha=0.8, zorder=0)
    ax2.axhline(0.0, color="#94A3B8", linewidth=1.0, zorder=1)
    ax2.axvline(2.0, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=1)

    ax2.plot(pe, A_exact, color="#0F172A", linestyle="--", linewidth=2.3, label="Exact Exponential", zorder=10)
    ax2.plot(pe, A_uds, color="#D55E00", linewidth=1.8, label=r"UDS: $A = 1$")
    ax2.plot(pe, A_cds, color="#0072B2", linewidth=1.8, label=r"CDS: $1 - 0.5|\mathrm{Pe}|$")
    ax2.plot(pe, A_hybrid, color="#009E73", linewidth=2.0, label=r"Hybrid: $\max(0,\, 1 - 0.5|\mathrm{Pe}|)$")
    ax2.plot(pe, A_power, color="#CC79A7", linewidth=2.0, label=r"Power-Law: $\max(0,\, (1 - 0.1|\mathrm{Pe}|)^5)$")

    ax2.text(2.15, 0.86, r"$|\mathrm{Pe}| = 2$", fontsize=9.0, color="#475569")
    ax2.text(6.6, -0.35, "Negative $A(|\\mathrm{Pe}|)$: CDS loses boundedness",
             ha="center", va="center", fontsize=8.8, color="#B91C1C", fontweight="bold")

    style_axes(ax2)
    ax2.set_xlabel(r"Cell Peclet Number $|\mathrm{Pe}| = |F / D|$")
    ax2.set_ylabel(r"Diffusion Weighting Function $A(|\mathrm{Pe}|)$")
    ax2.set_title(r"Patankar Diffusion Weighting Function $A(|\mathrm{Pe}|)$")
    ax2.set_xlim(0.0, 12.0)
    ax2.set_ylim(-0.55, 1.15)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=8.8)

    fig.suptitle("Error Localization & Theoretical Scheme Weighting Comparison",
                 fontsize=13.2, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "error_and_weighting.png", dpi=240)
    plt.close(fig)

    print("Successfully generated 4 figures in:", out_dir)


if __name__ == "__main__":
    main()
