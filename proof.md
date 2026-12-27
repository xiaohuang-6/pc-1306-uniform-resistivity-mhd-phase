# PC-1306: When does uniform-resistivity MHD describe the main phase of magnetic energy release?

**Problem:** [PC-1306 · When does uniform-resistivity MHD describe the main phase of magnetic energy release?](https://openrsi.foundation/openrsi-physics/#commons/p/PC-001306) (`PC-001306`, Plasma physics / Reconnection & MHD; `has_checker: false`).

**Claim:** `partial result`.

## Honest Scope

This work does **not** solve the full 3D kinetic, turbulent, or relativistic reconnection problem, does **not** compute global coronal magnetic energy release with self-consistent radiation/conduction or plasma heating feedback, and does **not** simulate astrophysical Lundquist numbers $S \sim 10^{12}$–$10^{15}$ directly. Instead, it establishes four independently verified pillars answering *when* uniform-resistivity MHD validly governs the main phase of magnetic energy release:

1. **Theorem 1** — Exact analytical & spectral plasmoid-instability and reconnection-rate theory (Sweet–Parker, visco-resistive Park–Monticello–White 1984, Loureiro–Schekochihin–Cowley 2007 equilibrium & dispersion relation solved via 60-dps `mpmath` and Chebyshev pseudospectral collocation, Uzdensky–Loureiro–Schekochihin 2010, Huang–Bhattacharjee 2010, Comisso–Bhattacharjee 2016 symmetry proof, Cassak–Shay–Drake 2005 bistability, Hesse et al. 2009, and Liu et al. 2017 exact algebraic radical optima).
2. **Theorem 2** — Exact Ji–Daughton (2011) $(S, \lambda)$ phase-diagram recursion, hierarchy termination, corrected vs. printed Dreicer runaway boundaries, exact Shi et al. (2026) collisionality-equivalence relation $\lambda_{\mathrm{mfp}}/\delta_{\mathrm{SP}}$ vs. $d_i/\delta_{\mathrm{SP}}$, and SI (CODATA 2022) classification of **8 benchmark plasmas** (solar flare, solar corona, solar chromosphere, solar tachocline, Earth's magnetotail substorm, MAST sawtooth, ITER sawtooth, and driven MRX).
3. **Theorem 3** — A deterministic zero-dependency C++17 2D incompressible visco-resistive Hall-MHD pseudo-spectral solver (`solver/mhd2d.cpp`) validated against exact 4-field whistler/Alfvén dispersion, ideal energy conservation, and cross-helicity conservation, plus a 26-run nonlinear reconnection & plasmoid-onset campaign (`data/mhd_campaign.csv`, `data/mhd_plasmoid.csv`) with Richardson/Roache GCI grid convergence and $O(10^{-10}\text{--}10^{-7})$ cumulative energy-balance closure.
4. **Theorem 4** — Verbatim primary-source audit across 9 primary PDFs strictly partitioned into `checked_by_calculation` vs. `manual_reading_only` (zero hardcoded `verified=True`/`confirmed=True` booleans). Every printed discrepancy below was checked directly on rendered PDF page images.

---

## Theorem 1 — Exact Reconnection-Rate & Plasmoid-Instability Theory

### 1.1 Visco-Resistive Sweet–Parker Scaling

For an incompressible, symmetric, steady-state current sheet of half-length $L$, half-thickness $\delta$, upstream reconnecting field $B$, Alfvén speed $v_A = B/\sqrt{\mu_0 \rho}$, magnetic diffusivity $\eta$, and kinematic viscosity $\nu$ (Lundquist number $S \equiv v_A L / \eta$, magnetic Prandtl number $P_m \equiv \nu / \eta$), mass conservation ($v_{\mathrm{in}} L = v_{\mathrm{out}} \delta$), flux balance ($v_{\mathrm{in}} = \eta / \delta$), and viscous-reduced outflow momentum balance ($v_{\mathrm{out}} = v_A / \sqrt{1 + P_m}$) yield (Park, Monticello & White 1984; SymPy-verified identically):

$$\frac{\delta}{L} = S^{-1/2}(1 + P_m)^{1/4}, \qquad E'_{\mathrm{SP}} = \frac{v_{\mathrm{in}}}{v_A} = S^{-1/2}(1 + P_m)^{-1/4}.$$

In uniform-resistivity MHD ($P_m = 1$, $S < S_c$), $E'_{\mathrm{SP}} \propto S^{-1/2}$ is far too slow for solar flares ($S \sim 10^{13}\text{--}10^{14}$, $E'_{\mathrm{SP}} \sim 10^{-7}$) or magnetotail substorms ($S \sim 10^{14}$, $E'_{\mathrm{SP}} \sim 10^{-7}$). Note that Comisso & Bhattacharjee (2016) `arXiv:1609.02998v1`, p. 2, **Eq. (1.3)** erroneously prints $(1 + P_m)^{+1/4}$ instead of $(1 + P_m)^{-1/4}$ (visually verified on PDF page 2; at $P_m = 15$ this inflates the rate by $(1+P_m)^{1/2} = 4.0\times$, contradicting their own Eq. (1.4)).

### 1.2 Loureiro–Schekochihin–Cowley (2007) Plasmoid Instability

For a Sweet–Parker sheet with linear Alfvénic outflow $\mathbf{u}_0 = (-\Gamma_0 x, \Gamma_0 y)$ and $\delta_{\mathrm{CS}} = (\eta/\Gamma_0)^{1/2}$, the LSC07 equilibrium profile (`astro-ph/0703631v2`, p. 2, Eq. (3)) is the scaled Dawson integral:

$$f(\xi) = \alpha e^{-\xi^2/2} \int_0^\xi e^{z^2/2}\, dz, \qquad \xi = \frac{x}{\delta_{\mathrm{CS}}}.$$

Matching $f(\pm \xi_0) = \pm 1$ at the turning point $f'(\xi_0) = 0$ gives $\alpha = \xi_0$ solving $1 - \xi_0 e^{-\xi_0^2/2} \int_0^{\xi_0} e^{z^2/2}\, dz = 0$. Certified evaluation (`mpmath` 60-dps and `python-flint` 80-dps Arb) gives:

$$\alpha = \xi_0 = 1.306929727719\ldots \quad (\text{printed } 1.31).$$

Evaluating the Hadamard finite-part integral in LSC07 **Eq. (15)** (subtracting the $1/(\alpha^2 z^2)$ pole, regularizing via $f(z) = \alpha z (1 - z^2/3 + \cdots)$) gives:

$$\alpha^2 \operatorname{FP} \int_{-\xi_0}^{\xi_0} \frac{dz}{f^2(z)} = 0.5673743960\ldots \quad (\text{printed } 0.57).$$

The inner–outer matched dispersion relation is LSC07 **Eq. (18)** (p. 3):

$$-\frac{\pi}{8} (\kappa \alpha)^{1/3} \Lambda^{5/4} \frac{\Gamma\!\left((\Lambda^{3/2} - 1)/4\right)}{\Gamma\!\left((\Lambda^{3/2} + 5)/4\right)} = \Delta' = \frac{2\alpha^2}{\kappa\epsilon},$$

where $\epsilon = (2/S)^{1/2}$, $\kappa = k_0 L_{\mathrm{CS}}/2$, and $\Lambda = (\gamma/\Gamma_0)\alpha^{-2/3}\kappa^{-2/3} \in (0, 1)$.

- **Small-$\Lambda$ (FKR) limit, Eq. (19):** Setting $\Lambda \ll 1$ gives exact prefactor $\alpha^2 \left(-\frac{16\Gamma(5/4)}{\pi\Gamma(-1/4)}\right)^{4/5} = 1.6280299824\ldots$ (printed `1.63`) with $\gamma/\Gamma_0 \approx 1.6280\,\kappa^{-2/5}\epsilon^{-4/5}$.
- **$\Lambda \to 1^-$ limit, Eq. (20):** Writing $\Lambda = 1 - \delta$, SymPy computes $\lim_{\delta\to 0}(\Lambda^{3/2}-1)/(4\delta) = -3/8$ and $\Gamma(3/2) = \sqrt{\pi}/2$, proving the exact second term $-\frac{\sqrt{\pi}}{3\alpha}\kappa^2\epsilon$.
- **Exact maximum across $S \in [10^4, 10^{12}]$:** Golden-section maximization of Eq. (18) (residual `1.305e-21`) confirms the asymptotic scaling exponents $\gamma_{\max}/\Gamma_0 = C_\gamma S^{1/4}$ (`C_gamma = 0.78334484`, exponent `0.2500000000`) and $\kappa_{\max} = C_\kappa S^{3/8}$ (`C_kappa = 1.464419`, exponent `0.3750000000`). Independent **Chebyshev pseudospectral collocation** (`N = 80`, `L = 12`) of the full linearized reduced-MHD system Eqs. (8)–(9) at $\epsilon = 10^{-2}$ ($S = 2\times 10^4$) gives $\gamma_{\max}/\Gamma_0 = 5.421846$ (ratio `0.582018` to the asymptotic formula, reflecting the expected finite-$\epsilon$ correction noted on LSC07 p. 4 that asymptotics require $\epsilon^{-1} \gtrsim 10^3$). Exact table values are stored in `data/certificates.json` (`theorem1.lsc07_table`).

### 1.3 Nonlinear Plasmoid Rate, Bistability & Macro-Scale Maximum Rate

- **ULS10 (2010) / HB10 (2010) / CB16 (2016):** For $S > S_c \sim 10^4$ ($S_c \approx 4\times 10^4$ in Huang & Bhattacharjee 2010), resistive Sweet–Parker layers shatter into a hierarchical plasmoid chain with $S$-independent rate $E'_{\mathrm{eff}} \sim S_c^{-1/2} \approx 0.01$ (HB10 measured $0.04/t_{\mathrm{rec}} \in [0.0057, 0.0075]$ for $t_{\mathrm{rec}} \in [5.30, 7.05]$), generalized by CB16 **Eq. (1.4)** to $E'_{\mathrm{eff}} \sim 10^{-2}(1 + P_m)^{-1/2}$. The HB10 linear-to-nonlinear plasmoid-number crossover $S^{3/8}/(2\pi) = S/S_c$ at $S_c = 4\times 10^4$ occurs at $S_{\mathrm{cross}} = (40000/(2\pi))^{8/5} = 1{,}219{,}574.11$ (printed `1.2 × 10^6`, `1.63%` rounding). Without coalescence, plasmoids saturate for $S > S_c^{3/2} = 10^6$; monster plasmoids reach $w_{\max} \sim 0.1 L$ for $S > S_c^{5/4} = 10^5$.
- **CB16 Eq. (2.4)–(2.6) choking proof:** For aspect ratio $L = \Delta$, point-reflection invariance $(v_x, v_y) \mapsto (-v_x, -v_y)$ forces $v_x = v_y = 0$ identically (verified via SymPy).
- **CSD05 (2005) bistability:** Resistive Sweet–Parker persists for $\eta > \eta_{\mathrm{sf}} \sim \mu_0 c_A d_i^2 / L$ ($\delta_{\mathrm{SP}} > d_i$), while Hall reconnection persists for $\eta < \eta_{\mathrm{fs}} \sim 0.1 \mu_0 c_A d_i$, yielding a bistable window $\eta_{\mathrm{sf}}/\eta_{\mathrm{fs}} = 10 d_i/L \ll 1$. For the CSD05 simulation box ($L = 102.4 d_i$, $B_{\mathrm{loc}} = 0.3 B_0$), $\eta'_{\mathrm{sf}} = 1/102.4 = 0.009765625$ and $\eta'_{\mathrm{fs}} = 0.03$.
- **Hesse et al. (2009) exact maximum:** Combining Cassak–Liu–Shay (2017) **Eqs. (3.1) and (4.3)** gives $E'_{\mathrm{Hesse}}(\alpha) = \alpha\sqrt{1-\alpha^2}$ ($\alpha = \delta/L$). SymPy proves its unique maximum on $(0,1)$ is **exactly $1/2 = 0.5$** at $\alpha = 1/\sqrt{2} = 0.70710678\ldots$, contradicting the CLS17 p. 8 text claim "near 0.4".
- **Liu et al. (2017) exact radical optima:** **Eq. (5)** gives $R_{0,\mathrm{NR}}(\alpha) = \alpha \left(\frac{1-\alpha^2}{1+\alpha^2}\right)^2 \sqrt{1-\alpha^2}$. SymPy factors the numerator of $R'_{0,\mathrm{NR}}(\alpha)$ as $-(1-\alpha^2)^{3/2}(2\alpha^4 + 9\alpha^2 - 1)$, giving the exact closed-form optimum:
  $$\alpha_{*,\mathrm{NR}} = \frac{\sqrt{\sqrt{89} - 9}}{2} = 0.329386221652\ldots, \qquad R_{0,\mathrm{NR}}(\alpha_{*,\mathrm{NR}}) = 0.201162416111\ldots$$
  (vs. printed `0.31` and `0.2`). In the ultra-relativistic limit ($\sigma_{x0} \to \infty$), $R_{0,\mathrm{rel}}(\alpha) = \alpha\frac{1-\alpha^2}{1+\alpha^2}$ satisfies $\alpha^4 + 4\alpha^2 - 1 = 0$, giving $\alpha_{*,\mathrm{rel}} = \sqrt{\sqrt{5}-2} = 0.485868271757\ldots$ and $R_{0,\mathrm{rel}}^{\max} = 0.300283106001\ldots$ (matching printed `0.3`).

---

## Theorem 2 — Phase-Diagram Boundaries, Dreicer Runaway & Collisionality Equivalence

### 2.1 Ji & Daughton (2011) Plasmoid Hierarchy Recursion

With $L_1 = \epsilon L$, $\delta_1 = L_1/\sqrt{S_1}$, $\lambda = L/\rho_s$ (or $L/d_i$ when antiparallel), and $N_j = (S_j/S_c)^\alpha$, SymPy verifies Eqs. (12)–(16) identically:

$$\mathcal{N}_j = \prod_{k=1}^j N_k = \left(\frac{S_1}{S_c}\right)^{1-(1-\alpha)^j}, \qquad S_j = S_1^{(1-\alpha)^{j-1}} S_c^{1-(1-\alpha)^{j-1}}.$$

For $S_1 > S_c$ and $0 < \alpha < 1$, $\ln(S_j/S_c) = (1-\alpha)^{j-1}\ln(S_1/S_c) > 0$ for every finite $j$, proving the idealized hierarchy terminates either at the finite-$N_{\min}$ cutoff $j_{\max}$ (**Eq. 17**) or when $\delta_j$ drops to the ion kinetic scale $\rho_s$ (**Eq. 18**):

$$S = S_c^{(1-c)/2} (\epsilon\lambda)^{1+c}, \qquad c = \frac{(1-\alpha)^{j-1}}{2 - (1-\alpha)^{j-1}},$$

which limits ($c \to 0$) to the **multiple X-line collisional ↔ hybrid** boundary (**Eq. 20**): $S = \sqrt{S_c}\,\epsilon\lambda$.

### 2.2 Corrected Dreicer Runaway Boundaries (JD11 Eqs. 27–31)

JD11 **Eq. (27)** is algebraically exact (with $E_D = \sqrt{m_e T_e}\nu_{ei}/e$, $\eta = m_e\nu_{ei}/(n e^2)$, $j = B_R/(\mu_0\delta_{\mathrm{SP}})$, $\beta = 2(\rho_s/d_i)^2$, $T_e = T_i$):

$$\frac{E_R}{E_D} = \frac{2\sqrt{2}}{\beta}\frac{B_R}{B_T}\sqrt{\frac{m_e}{m_i}}\frac{\rho_s}{\delta_{\mathrm{SP}}}.$$

Setting $E_R/E_D = 1$ with $\delta_{\mathrm{SP}}/\rho_s = \epsilon\lambda/\sqrt{S}$ (single X-line) and $\delta_j/\rho_s = \epsilon\lambda\sqrt{S_c}/S$ (deep hierarchy) yields:

$$S_{\mathrm{runaway}}^{(1)} = \frac{\epsilon^2 \beta^2}{8}\left(\frac{B_T}{B_R}\right)^2\frac{m_i}{m_e}\lambda^2, \qquad S_{\mathrm{runaway}}^{(\mathrm{multi})} = \frac{\epsilon\beta}{2\sqrt{2}}\frac{B_T}{B_R}\sqrt{\frac{m_i}{m_e}}\sqrt{S_c}\,\lambda.$$

In contrast, JD11 **Eq. (28)** and **Eq. (30)** (visually inspected on PDF pp. 12–13) omit $\epsilon$ and print denominators $128$ and $8\sqrt{2}$ — off by exact factors of **$4\times$** and **$2\times$** relative to $\epsilon = 1/2$! For JD11's illustrative parameters ($\beta = 0.01$, $B_T/B_R = 10$, $m_i/m_e = 1836$, $\epsilon = 1/2$):
- **Single X-line Eq. (29):** exact `S = 0.57375 λ^2` (lies **above** Eq. (5) `0.25 λ^2`), vs. printed `0.14 λ^2` (`0.1434375`, which lies **below** Eq. (5)).
- **Multiple X-line Eq. (31):** exact `S = 0.75746 √S_c λ`, vs. printed `0.38 √S_c λ` (`0.37873`).

### 2.3 Exact Shi et al. (2026) Collisionality Equivalence Theorem

With $v_{te} = \sqrt{k_v T_e/m_e}$, $\eta/\mu_0 = \alpha_\eta d_e^2/\tau_{ei}$, $\lambda_{\mathrm{mfp}} = v_{te}\tau_{ei}$, $T_i = T_e$, and $\beta_i = 2\mu_0 n T_i / B^2$, SymPy proves the exact identity:

$$\frac{d_i}{\delta_{\mathrm{SP}}} = \left(\frac{2}{k_v \alpha_\eta^2}\frac{m_i}{m_e \beta_i S}\right)^{1/4} \left(\frac{\lambda_{\mathrm{mfp}}}{\delta_{\mathrm{SP}}}\right)^{1/2}.$$

Thus, for $k_v = 2$ and Braginskii $\alpha_\perp = 1$, the prefactor is $\left(\frac{m_i}{m_e \beta_i S}\right)^{1/4}$. Shi et al. (2026) (`PRL 136, 085101`, p. 085101-3) drops $\beta_i^{-1/4}$ and inserts an unexplained factor $1/4$ in printing $(m_i/4m_e/S)^{1/4}$. While that prefactor is $O(1)$ in MRX ($S \sim 10^2\text{--}10^3$, $\beta_i \sim 0.16\text{--}1$, D$^+$), **it collapses by $>10^2\times$ in high-$S$ astrophysical plasmas** (e.g., `7.63e-3` in CLS17 solar flare, `9.23e-3` in JD11 solar corona, `1.85e-3` in magnetotail substorm, `2.71e-4` in solar tachocline).

### 2.4 SI Classification of 8 Benchmark Plasmas (`data/phase_diagram_table.csv`)

Using CODATA 2022 constants, NRL $\ln\Lambda$, and Braginskii $\eta_\perp$ ($S_c = 10^4$, $\lambda_c = 50$, $\epsilon = 1/2$, kinetic scale $\rho_s$ when $B_T > 1.5 B_R$ else $d_i$):

| Plasma | $S$ | $\delta_{\mathrm{SP}}/k_{\mathrm{ion}}$ | $\delta_c/d_i$ | $E_R/E_D$ (SP) | $\lambda_{\mathrm{mfp}}/\delta_{\mathrm{SP}}$ | Shi26 exact fac | Phase | Uniform-resistive MHD valid? |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Solar Flare (CLS17, antipar.) | `2.24e+14` | `4.82e-01` ($d_i$) | `3.22e-06` | `1.39e+00` | `7.38e+04` | `7.633e-03` | `multi_X_collisionless` | **No** |
| Solar Corona (JD11, guide) | `1.26e+13` | `1.38e+01` ($\rho_s$) | `5.53e-06` | `1.19e+00` | `3.05e+05` | `9.232e-03` | `multi_X_hybrid` | **No** (terminates kinetic) |
| Solar Chromosphere (JD11) | `3.20e+08` | `5.47e+04` ($\rho_s$) | `2.17e+00` | `1.20e-03` | `1.96e-04` | `1.838e-01` | `multi_X_collisional` | **Yes** (plasmoid MHD) |
| Solar Tachocline (JD11) | `4.22e+08` | `1.19e+05` ($\rho_s$) | `1.65e+06` | `3.44e-15` | `1.19e-10` | `2.712e-04` | `multi_X_collisional` | **Yes** (plasmoid MHD) |
| Magnetotail Substorm (CLS17) | `3.74e+14` | `3.43e-06` ($d_i$) | `1.77e-11` | `3.91e+04` | `9.43e+15` | `1.846e-03` | `multi_X_collisionless` | **No** |
| MAST Sawtooth (CLS17, D$^+$) | `7.56e+04` | `4.50e-02` ($\rho_s$) | `3.60e-03` | `1.44e-01` | `7.59e+05` | `1.159e-01` | `single_X_collisionless` | **No** |
| ITER Sawtooth (JD11, D$^+$) | `3.17e+08` | `2.06e-02` ($\rho_s$) | `1.96e-05` | `3.95e-01` | `4.08e+08` | `1.418e-02` | `multi_X_collisionless` | **No** |
| MRX Driven (Shi26, D$^+$) | `1.38e+02` | `2.37e-01` ($d_i$) | `2.02e+00` | `3.47e-01` | `9.81e-01` | `4.265e+00` | `single_X_collisionless` | **No** (transition edge) |

**Direct answer to PC-1306:** Uniform-resistivity MHD describes the *main phase* of magnetic energy release **only** in the collisional sub-space where **both** $\delta_{\mathrm{SP}} > \min(d_i, \rho_s)$ (single X-line for $S < S_c$) **and**, for $S > S_c$, the critical inter-plasmoid layer satisfies $\delta_c = \sqrt{S_c}\eta/(\mu_0 v_A) > \min(d_i, \rho_s)$ (equivalently $S < \sqrt{S_c}\epsilon\lambda$ and $E_R < E_D$). Dense cool layers such as the solar chromosphere and tachocline satisfy this criterion; solar flares, the magnetotail during substorms, and fusion sawteeth (MAST, ITER) do **not** (consistent with ULS10 Eq. (6), since $N_D \gg 1$ forces $\delta_c \ll d_i$). Note that in strong-guide-field tokamaks ($B_T/B_R \sim 75\text{--}100$), two-fluid $\rho_s$ breakdown precedes global SP Dreicer runaway ($E_R/E_D \sim 0.14\text{--}0.40$).

---

## Theorem 3 — 2D Incompressible Visco-Resistive Hall-MHD Campaign (`solver/mhd2d.cpp`)

### 3.1 Formulation & Exact Conservation

We solve the periodic 2D incompressible visco-resistive Hall-MHD system in $(\omega, \psi, v_z, B_z)$ form with $\omega = \nabla^2\phi$, $j = \nabla^2\psi$, $\mathbf{u} = (-\partial_y\phi, \partial_x\phi)$, $\mathbf{B}_\perp = (-\partial_y\psi, \partial_x\psi)$, $\{f,g\} = \partial_x f\partial_y g - \partial_y f\partial_x g$, exact radix-2 2D FFT, 2/3-rule dealiasing, and classical RK4:

$$\partial_t\omega + \{\phi,\omega\} = \{\psi, j\} + \nu\nabla^2\omega, \qquad \partial_t\psi + \{\phi,\psi\} = d_i\{B_z,\psi\} + \eta\nabla^2\psi,$$
$$\partial_t v_z + \{\phi, v_z\} = \{\psi, B_z\} + \nu\nabla^2 v_z, \qquad \partial_t B_z + \{\phi, B_z\} = \{\psi, v_z\} + d_i\{\psi, j\} + \eta\nabla^2 B_z.$$

The total energy $E = \frac{1}{2}\int (|\nabla\phi|^2 + |\nabla\psi|^2 + v_z^2 + B_z^2)\,dA$ obeys exact balance $dE/dt = -\nu\int(\omega^2 + |\nabla v_z|^2)\,dA - \eta\int(j^2 + |\nabla B_z|^2)\,dA$. For a uniform guide field $B_0\hat{x}$, single-mode plane waves satisfy the exact nonlinear 4-field dispersion relation $\omega_\pm = \frac{\omega_A}{2}\left(\sqrt{(k d_i)^2 + 4} \pm k d_i\right)$ with $\omega_A = k_x B_0$ and damping $e^{-\eta k^2 t}$ (for $\nu = \eta$).

### 3.2 Linear Validation, Grid Convergence & Nonlinear Crossover (Slurm Job `64029498`)

- **Linear & ideal checks (`data/mhd_linear_check.csv`):**
  - `alfven_wave` ($d_i=0$): dispersion rel. err `1.65e-10`, energy err `1.37e-12`, cross-helicity err `2.70e-14`.
  - `whistler_damp` ($d_i=0.5, \eta=\nu=0.02$): damped eigenmode rel. err `2.67e-11`, energy-budget err `1.76e-08`.
  - `whistler_disp` ($d_i=2.0$): dispersive whistler rel. err `6.17e-11`, energy err `6.50e-13`.
  - `ideal_mhd` ($64\times 64, t=2$): energy err `3.92e-10`, cross-helicity err `2.29e-09`.
  - `ideal_hall` ($64\times 64, d_i=0.25, t=2$): energy err `9.19e-08` while $H_c$ drifts by `0.936` (Hall breaks $H_c$ while conserving $E$).
- **Grid convergence (`64x32 -> 128x64 -> 256x128`, $\eta=\nu=0.01$, $w_0=0.40$, $t=10$):**
  - Resistive ($d_i=0$): $E'_{\mathrm{ohm}} = 0.02503 \to 0.02602 \to 0.02603$ (Roache GCI **`4.38e-06`**); $\Delta\psi = 0.0941 \to 0.0926 \to 0.0926$; energy-budget err `5.56e-09`.
  - Hall ($d_i=0.4$): $E'_{\mathrm{fd}} = 0.03116 \to 0.02770 \to 0.02763$ (Roache GCI **`6.78e-05`**); $E'_{\mathrm{ohm}} = 0.02585 \to 0.03195 \to 0.03426$ (GCI **`0.0514`**); $\Delta\psi = 0.1741 \to 0.1525 \to 0.1526$; energy-budget err `9.53e-10`.
- **Controlled $(S, d_i)$ reconnection scan (`data/mhd_campaign.csv`, all 23 runs energy-budget err $\le 3.47\times 10^{-7}$):**
  - Pure resistive MHD ($d_i = 0$): out-of-plane field $B_{z,\max} = 0$ **identically**. In the dynamically thinned sheet regime ($S \in \{1256.6, 2513.3, 5026.5\}$), log-log fits give $E'_{\mathrm{ohm}} \propto S^{-0.4894}$ and $\delta_{\min} \propto S^{-0.5106}$ — matching Sweet–Parker $S^{-1/2}$ within `2.1%`!
  - Hall-MHD crossover at $\eta = 0.005$ ($S = 1256.6$, $\delta_{\mathrm{SP}} = 0.177$):
    - $d_i = 0$: $E'_{\mathrm{fd,peak}} = 0.01998$, $\Delta\psi = 0.1598$, $B_{z,\max} = 0$.
    - $d_i = 0.15$ ($\delta_{\mathrm{SP}}/d_i = 1.18$): $E'_{\mathrm{fd,peak}} = 0.02356$ (`1.18x`), $B_{z,\max} = 0.0619$.
    - $d_i = 0.30$ ($\delta_{\mathrm{SP}}/d_i = 0.59$): $E'_{\mathrm{fd,peak}} = 0.03852$ (`1.93x`), $B_{z,\max} = 0.1039$.
    - $d_i = 0.50$ ($\delta_{\mathrm{SP}}/d_i = 0.35$): $E'_{\mathrm{fd,peak}} = 0.11270$ (**`5.64x`** boost, nonlinear peak at $t = 13.56$), $\Delta\psi = 0.6170$ (`3.86x`), $B_{z,\max} = 0.2162$, energy-budget err `2.64e-09`.
  - Hall-MHD crossover at $\eta = 0.0025$ ($S = 2513.3$, $\delta_{\mathrm{SP}} = 0.125$): $d_i = 0.30$ ($\delta_{\mathrm{SP}}/d_i = 0.42$) boosts $E'_{\mathrm{fd,peak}}$ by **`5.05x`** (`0.01513 -> 0.07640`, $B_{z,\max} = 0.1612$).
  - At high resistivity ($\eta = 0.02$, $S = 314.2$, $\delta_{\mathrm{SP}} = 0.354 > d_i$), Ohmic peaks coincide to 5 digits (`0.05688`).
- **Higher-$S$ multi-mode plasmoid-onset check (`data/mhd_plasmoid.csv`, $w_0 = 0.14$, seeded $m = 2\text{--}10$):**
  - $S = 3142$ ($256\times 128$): `max_xpts = 8`, $\delta_{\min} = 0.1152$, $E'_{\mathrm{fd}} = 0.01414$, budget err `2.61e-09`.
  - $S = 12566$ ($512\times 128$): `max_xpts = 8`, $\delta_{\min} = 0.0562$, $E'_{\mathrm{fd}} = 0.02004$, budget err `2.97e-10`.
  - $S = 25133$ ($512\times 128$): `max_xpts = 9` (additional secondary X-point formed), $\delta_{\min} = 0.0505$, $E'_{\mathrm{fd}} = 0.04420$, budget err `1.99e-10`.
  - *Honest caveat:* Because $m = 2\text{--}10$ harmonics were seeded and $t_{\mathrm{end}} = 8$, these runs demonstrate early secondary thinning and X-point creation rather than an asymptotic stochastic plasmoid chain at $S \gg 10^5$.

---

## Theorem 4 — Primary-Source Audit (`data/certificates.json`)

Every audit entry is programmatically tagged `checked_by_calculation` (12 entries) or `manual_reading_only` (1 entry) with zero hardcoded `verified=True`/`confirmed=True` booleans. Visual PDF page inspection confirmed every printed equation/typo before flagging (specifically preventing a `gs txtwrite` false positive on ULS10 Eq. (6), where $S_c^{1/2}$ *is* correctly printed on PDF p. 4).

Key verified discrepancies flagged across the 9 primary PDFs:
1. **Comisso & Bhattacharjee (2016), `arXiv:1609.02998v1`, p. 2, Eq. (1.3):** Prints $(1 + P_m)^{+1/4}$ instead of Park–Monticello–White (1984) $(1 + P_m)^{-1/4}$ (`4.0x` error at $P_m = 15$).
2. **Ji & Daughton (2011), `arXiv:1109.0756v1`, pp. 12–13, Eqs. (28)–(31):** Omit $\epsilon$ and carry extra $1/4$ and $1/2$ factors relative to Eq. (27) = 1 at $\epsilon = 1/2$, shifting Eq. (29) from `0.14 λ^2` (below Eq. (5) `0.25 λ^2`) to `0.57375 λ^2` (above Eq. (5)), and Eq. (31) from `0.38 √S_c λ` to `0.75746 √S_c λ`.
3. **Cassak, Liu & Shay (2017), `arXiv:1708.03449v1`, p. 3 Eq. (2.4) & p. 8 Eqs. (3.1),(4.3):** Substorm uses rounded $c_A \simeq 10^6$ m/s vs. exact proton $1.379\times 10^6$ m/s (`E' = 0.0385` vs. printed `0.053`, `37.7%` higher relative to exact); Hesse et al. max of $(\delta/L)\sqrt{1-(\delta/L)^2}$ is exact `0.5` at $1/\sqrt{2}$, not "near 0.4".
4. **Shi et al. (2026), `PRL 136, 085101`, p. 085101-3 & p. 085101-5:** Printed $(m_i/4m_e/S)^{1/4}$ omits $\beta_i^{-1/4}$ and Braginskii convention (holds $O(1)$ at MRX, fails by $>10^2\times$ in solar corona); p. 085101-5 LHDW power balance $P_{\mathrm{LHDW}} = J_Y D_Y = 1.2$ MW/m$^3$ vs. $P_\Omega = 4$ MW/m$^3$ is exact ($J_Y = 200$ kA/m$^2$, $|\delta n_e|/\langle n_e\rangle = 0.248$), noting the notation typo $\langle\delta E_Y\rangle$ where amplitude $|\delta E_Y|$ is meant.
5. **Loureiro, Schekochihin & Cowley (2007), `arXiv:astro-ph/0703631v2`, p. 3:** Equilibrium $\alpha = 1.3069$, Eq. (15) HFP `0.5674`, and Eq. (19) prefactor `1.6280` are exact; three printed typos on PDF p. 3: missing $\Psi$ in $\Phi = \lambda/f(\xi)$, $C_2^\pm$ printed where $C_1^\pm$ is meant, and $f^2(\xi)$ in Eq. (13)'s dummy integrand.
6. **Liu et al. (2017), `arXiv:1611.07859v1`, pp. 3–4:** Eq. (5) and relativistic PIC numbers closely verified; exact $\alpha_{*,\mathrm{NR}} = \frac{1}{2}\sqrt{\sqrt{89}-9} = 0.3294$ (vs. rounded `0.31`), $R_{0,\mathrm{NR}}^{\max} = 0.2012$ (vs. `0.2`).

**Open question remaining:** Full 3D collisionless kinetic/PIC dynamics with self-consistent anomalous resistivity, electron runaway ($E > E_D$), and large-$S$ ($S \gg 10^5$) coupled radiative-MHD flare evolution remain outside the scope of this partial result.
