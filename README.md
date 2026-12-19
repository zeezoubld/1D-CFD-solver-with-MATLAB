# 1D Steady Convection–Diffusion CFD Solver (MATLAB)

[![MATLAB](https://img.shields.io/badge/MATLAB-R2016b%2B-0076A8?logo=mathworks&logoColor=white)](https://www.mathworks.com/products/matlab.html)
[![Method](https://img.shields.io/badge/Method-Finite%20Volume%20(FVM)-009E73)](#governing-equation--analytical-solution)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A clean, modular **1D Finite Volume Method (FVM)** solver in MATLAB implementing and benchmarking five classical convection–diffusion discretization schemes against the exact analytical solution:

- **UDS** — First-Order Upwind Differencing Scheme
- **CDS** — Second-Order Central Differencing Scheme
- **Hybrid** — Spalding's Hybrid Differencing Scheme
- **Power-Law** — Patankar's Power-Law Scheme
- **QUICK** — Leonard's Quadratic Upstream Interpolation for Convective Kinematics

Includes an interactive CLI solver (`main.m`), a full grid-refinement benchmark (`comparison_schemes.m`), an automated MATLAB verification suite (`tests/verify_schemes.m`), and a reproducible plotting script (`scripts/generate_figures.py`).

---

## Governing Equation & Analytical Solution

The solver considers the steady 1D convection–diffusion transport of a general scalar property $\phi(x)$ over a domain $x \in [0, L]$ with constant density $\rho$, velocity $u$, and diffusion coefficient $\Gamma$:

$$\frac{d}{dx}(\rho u \phi) = \frac{d}{dx}\left(\Gamma \frac{d\phi}{dx}\right), \qquad \phi(0) = \phi_0, \quad \phi(L) = \phi_L$$

Defining the convective mass flux $F = \rho u$, cell diffusion conductance $D = \Gamma / \Delta x$, cell Peclet number $\mathrm{Pe} = F / D$, and domain Peclet number $\mathrm{Pe}_L = \rho u L / \Gamma$, the exact analytical solution is:

$$\phi(x) = \begin{cases} \phi_0 + (\phi_L - \phi_0)\dfrac{x}{L}, & \mathrm{Pe}_L = 0 \\[10pt] \phi_0 + (\phi_L - \phi_0)\dfrac{e^{\mathrm{Pe}_L x/L} - 1}{e^{\mathrm{Pe}_L} - 1}, & \mathrm{Pe}_L \neq 0 \end{cases}$$

> `schemes/analyticalSolution.m` evaluates the exact solution using an overflow-safe reformulation for large positive $\mathrm{Pe}_L$ and handles the pure-diffusion limit ($\mathrm{Pe}_L = 0$) smoothly.

---

## Implemented Discretization Schemes

All schemes assemble a sparse linear system $A \boldsymbol{\phi} = \mathbf{b}$ on a uniform cell-centered finite-volume grid ($x_i = (i - \tfrac{1}{2})\Delta x$) and support both positive ($u \ge 0$) and reversed ($u < 0$) flow.

| Scheme | Function | Interior Weighting / Stencil | Formal Order | Boundedness Limit | Key Characteristics |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **UDS** | `UDS.m` | $a_W = D + \max(F,0)$, $a_E = D + \max(-F,0)$ | 1st | Unconditional | Always monotone & bounded; suffers from false (numerical) diffusion |
| **CDS** | `CDS.m` | $a_W = D + \tfrac{F}{2}$, $a_E = D - \tfrac{F}{2}$ | 2nd | $\|\mathrm{Pe}\| < 2$ | Accurate on fine grids; develops spatial oscillations for $\|\mathrm{Pe}\| \ge 2$ |
| **Hybrid** | `Hybrid.m` | $a_W = \max(F, D+\tfrac{F}{2}, 0)$, $a_E = \max(-F, D-\tfrac{F}{2}, 0)$ | 2nd / 1st | Unconditional | Switches from CDS ($\|\mathrm{Pe}\|<2$) to pure upwind convection ($\|\mathrm{Pe}\|\ge 2$) |
| **Power-Law** | `PowerLaw.m` | $A(\|\mathrm{Pe}\|) = \max\!\left((1 - 0.1\|\mathrm{Pe}\|)^5,\, 0\right)$ | Exponential fit | Unconditional | Closely approximates the exact 1D exponential profile across all $\mathrm{Pe}$ |
| **QUICK** | `QUICK.m` | 3-point upstream quadratic (`WW, W, P, E`) + quadratic wall gradients | 3rd (conv.) | $\|\mathrm{Pe}\| < \tfrac{8}{3}$ | High accuracy with minimal numerical diffusion; slight overshoot for $\|\mathrm{Pe}\| \ge 8/3$ |

---

## Visual Results & Benchmark Analysis

All benchmark plots below use the classic convection-dominated Versteeg & Malalasekera test case:

$$L = 1\text{ m}, \quad \rho = 1\text{ kg/m}^3, \quad u = 2.5\text{ m/s}, \quad \Gamma = 0.1\text{ kg/(m}\cdot\text{s)}, \quad \phi(0) = 1, \quad \phi(L) = 0 \quad (\mathrm{Pe}_L = 25)$$

### 1. Scheme Comparison ($N = 20,\;\mathrm{Pe} = 1.25$)

With $\mathrm{Pe} = 1.25 < 2$, every scheme is stable. Zooming into the steep outlet boundary layer ($x \in [0.65, 1.00]$) highlights UDS's numerical smearing, CDS's slight overestimate, QUICK's tight tracking, and Power-Law's near-exact match.

![Scheme comparison at N=20](assets/scheme_comparison_N20.png)

### 2. High-Peclet Boundedness & Stability Regimes ($\mathrm{Pe} = 5.0$ and $\mathrm{Pe} = 2.5$)

- At **$N = 5$ ($\mathrm{Pe} = 5.0$)**, both stability thresholds ($\mathrm{Pe} = 2$ for CDS, $\mathrm{Pe} = 8/3 \approx 2.67$ for QUICK) are exceeded: CDS oscillates wildly ($\phi_5 = 2.46$, dipping to $0.35$) and QUICK overshoots ($\phi_5 = 1.76$), whereas **UDS, Hybrid, and Power-Law remain strictly bounded within $[0, 1]$**.
- At **$N = 10$ ($\mathrm{Pe} = 2.5$)**, the cell Peclet number lies between $2$ and $8/3$: CDS still overshoots ($\phi_{10} = 1.25$), while **QUICK becomes completely bounded** and Power-Law achieves $L_2 = 1.51 \times 10^{-3}$ on just 10 cells.

![High-Peclet stability regimes](assets/peclet_instability.png)

### 3. Grid Convergence Study ($N = 10 \dots 160$)

Mesh refinement confirms the theoretical convergence slopes: **UDS** approaches 1st order ($O(\Delta x)$), **CDS** and **Hybrid** converge cleanly at 2nd order ($O(\Delta x^2)$), **QUICK** exhibits ~3rd-order convective convergence across $N = 10 \to 80$ before transitioning toward the 2nd-order central-diffusion limit, and **Power-Law** yields the lowest error across every grid resolution.

![Grid convergence L2 and Linf](assets/grid_convergence.png)

### 4. Spatial Error Localization & Patankar Weighting Function $A(|\mathrm{Pe}|)$

Errors concentrate inside the thin exponential boundary layer near $x = 1$. Comparing Patankar's dimensionless diffusion weighting function $A(|\mathrm{Pe}|)$ explains *why*: Power-Law hugs the exact exponential curve $\frac{|\mathrm{Pe}|}{e^{|\mathrm{Pe}|}-1}$, CDS goes negative past $|\mathrm{Pe}| = 2$ (causing unbounded oscillations), and UDS holds $A = 1$ everywhere (introducing artificial diffusion).

![Spatial error and Patankar weighting function](assets/error_and_weighting.png)

---

## Numerical Benchmark Tables ($\mathrm{Pe}_L = 25$)

### $L_2$ Error Norm

| $N$ | $\mathrm{Pe}$ | UDS | CDS | Hybrid | Power-Law | QUICK |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 2.500 | `6.0781e-02` | `1.6967e-01` | `5.0499e-02` | **`1.5062e-03`** | `7.3332e-02` |
| 20 | 1.250 | `3.8165e-02` | `3.9239e-02` | `1.8306e-02` | **`8.0230e-04`** | `1.1402e-02` |
| 40 | 0.625 | `2.3499e-02` | `9.5719e-03` | `4.9911e-03` | **`3.5820e-04`** | `1.3692e-03` |
| 80 | 0.312 | `1.3396e-02` | `2.3777e-03` | `1.2768e-03` | **`1.2049e-04`** | `1.7569e-04` |
| 160 | 0.156 | `7.2086e-03` | `5.9347e-04` | `3.2106e-04` | **`3.4979e-05`** | `6.0771e-05` |

### $L_\infty$ (Maximum) Error Norm

| $N$ | $\mathrm{Pe}$ | UDS | CDS | Hybrid | Power-Law | QUICK |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 2.500 | `1.5794e-01` | `5.3650e-01` | `1.5794e-01` | **`4.4399e-03`** | `2.3081e-01` |
| 20 | 1.250 | `1.2015e-01` | `1.6026e-01` | `8.0123e-02` | **`2.8129e-03`** | `4.7846e-02` |
| 40 | 0.625 | `7.8921e-02` | `4.4116e-02` | `3.0289e-02` | **`1.2653e-03`** | `7.9119e-03` |
| 80 | 0.312 | `4.7559e-02` | `1.1595e-02` | `9.5195e-03` | **`4.4345e-04`** | `1.1326e-03` |
| 160 | 0.156 | `2.5993e-02` | `2.9738e-03` | `2.6874e-03` | **`1.2857e-04`** | `2.1878e-04` |

### Observed $L_2$ Convergence Order $p = \log_2(E_N / E_{2N})$

| Grid Refinement | UDS | CDS | Hybrid | Power-Law | QUICK |
| :---: | ---: | ---: | ---: | ---: | ---: |
| $10 \to 20$ | 0.671 | 2.112 | 1.464 | 0.909 | 2.685 |
| $20 \to 40$ | 0.700 | 2.035 | 1.875 | 1.163 | 3.058 |
| $40 \to 80$ | 0.811 | 2.009 | 1.967 | 1.572 | 2.962 |
| $80 \to 160$ | 0.894 | 2.002 | 1.992 | 1.784 | 1.532 |

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/zeezoubld/1D-CFD-solver-with-MATLAB.git
cd 1D-CFD-solver-with-MATLAB
```

### 2. Run the interactive solver (MATLAB)

Open MATLAB in the repository root and run:

```matlab
main
```

Enter your physical parameters ($L, N, \rho, u, \Gamma, \phi_0, \phi_L$) and select any individual scheme (`1`–`5`) or `6` to compare all five schemes simultaneously.

### 3. Run the full comparison & convergence study (MATLAB)

```matlab
comparison_schemes
```

Prints the complete $L_2$, $L_\infty$, and observed-order tables and opens four MATLAB comparison figures. Set `save_figures = true;` near the top of `comparison_schemes.m` to export 300-DPI PNGs to `results/`.

### 4. Run the automated verification suite (MATLAB)

```matlab
run('tests/verify_schemes.m')
```

Verifies pure-diffusion exactness ($u = 0$), constant-field conservation, reversed-flow symmetry ($u < 0$), boundedness at $\mathrm{Pe} = 5$, Versteeg & Malalasekera Examples 5.2 & 5.3, high-Peclet overflow safety ($\mathrm{Pe}_L = 1000$), and asymptotic 2nd-order convergence.

### 5. Regenerate README figures (Python, optional)

```bash
python scripts/generate_figures.py
```

Requires `numpy` and `matplotlib`.

---

## Repository Structure

```text
1D-CFD-solver-with-MATLAB/
├── main.m                          # Interactive 1D FVM solver (single scheme or compare all)
├── comparison_schemes.m            # Grid convergence & high-Peclet benchmark script
├── schemes/
│   ├── UDS.m                       # First-order Upwind Differencing Scheme
│   ├── CDS.m                       # Second-order Central Differencing Scheme
│   ├── Hybrid.m                    # Spalding's Hybrid Differencing Scheme
│   ├── PowerLaw.m                  # Patankar's Power-Law Scheme
│   ├── QUICK.m                     # Leonard's QUICK scheme (3rd-order convective, bidirectional)
│   └── analyticalSolution.m        # Overflow-safe exact analytical solver (handles Pe = 0)
├── tests/
│   └── verify_schemes.m            # Automated 7-test MATLAB verification suite
├── scripts/
│   └── generate_figures.py         # Reproducible Python/Matplotlib figure generator
├── assets/
│   ├── scheme_comparison_N20.png   # Full domain & boundary-layer zoom at N = 20
│   ├── peclet_instability.png      # Stability comparison at Pe = 5.0 and Pe = 2.5
│   ├── grid_convergence.png        # L2 and L-infinity log-log convergence plots
│   └── error_and_weighting.png     # Pointwise error & Patankar weighting function A(|Pe|)
├── .gitignore
├── LICENSE
└── README.md
```

---

## References

1. H. K. Versteeg and W. Malalasekera, *An Introduction to Computational Fluid Dynamics: The Finite Volume Method*, 2nd ed., Pearson Education, 2007 (Chapter 5).
2. S. V. Patankar, *Numerical Heat Transfer and Fluid Flow*, Hemisphere Publishing, 1980 (Chapter 5).
3. B. P. Leonard, "A stable and accurate convective modelling procedure based on quadratic upstream interpolation," *Computer Methods in Applied Mechanics and Engineering*, 19(1):59–98, 1979.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
