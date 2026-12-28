# PC-1306: When does uniform-resistivity MHD describe the main phase of magnetic energy release?

**Problem:** [PC-1306 · When does uniform-resistivity MHD describe the main phase of magnetic energy release?](https://openrsi.foundation/openrsi-physics/#commons/p/PC-001306) (`PC-001306`, Plasma physics / Reconnection & MHD; `has_checker: false`).

**Claim:** `partial result`.

## Honest Scope

This work does **not** solve the full 3D kinetic, turbulent, or relativistic reconnection problem, does **not** compute global coronal magnetic energy release with self-consistent radiation/conduction or plasma heating feedback, and does **not** simulate astrophysical Lundquist numbers $S \sim 10^{12}$–$10^{15}$ directly. Instead, it establishes four independently verified pillars addressing local and analytical aspects of *when* uniform-resistivity MHD holds (explicitly **not** bounding the global fraction of magnetic energy released before vs. after threshold crossing in a defined natural event class):

1. **Theorem 1** — Exact analytical & spectral plasmoid-instability and reconnection-rate theory (Sweet–Parker, visco-resistive Park–Monticello–White 1984, Loureiro–Schekochihin–Cowley 2007 equilibrium & dispersion relation solved via 60-dps `mpmath` and Chebyshev pseudospectral collocation, Uzdensky–Loureiro–Schekochihin 2010, Huang–Bhattacharjee 2010, Comisso–Bhattacharjee 2016 symmetry proof, Cassak–Shay–Drake 2005 bistability, Hesse et al. 2009, and Liu et al. 2017 exact algebraic radical optima).
2. **Theorem 2** — Exact Ji–Daughton (2011) $(S, \lambda)$ phase-diagram recursion, hierarchy termination, corrected vs. printed Dreicer runaway boundaries (and arbitrary-$(T_e, T_i)$ generalization), exact generalized Shi et al. (2026) collisionality-equivalence relation with $\beta_{e,R}$, $T_i/T_e$, $Z$, $(k_v, \alpha_\eta)$, and measured sheet thickness $\delta$, plus a **local current-sheet regime test** (CODATA 2022, one justified kinetic scale per field geometry, Dreicer enforced in global SP and relevant secondary sheets) across **8 benchmark plasmas**.
3. **Theorem 3** — A deterministic zero-dependency C++17 2D incompressible visco-resistive Hall-MHD pseudo-spectral solver (`solver/mhd2d.cpp`) validated against exact 4-field whistler/Alfvén dispersion, ideal energy conservation, and cross-helicity conservation, plus a 23-run nonlinear reconnection campaign (`data/mhd_campaign.csv`), a 9-run dynamical-vs-`t=0` Ohmic audit (`data/mhd_ohmic_audit.csv`), a 3-run seeded multi-mode archive (`data/mhd_plasmoid.csv`) paired with 6 seeded-vs-unseeded 2D-tracked control runs (`data/mhd_plasmoid_controls.csv`), **and** a 12-run 2D critical-point tracking, Hessian classification, X–O gradient-flow connectivity, local induction-balance, and grid-refinement diagnostic suite (`data/mhd_hall_2d_diag.csv`, `128x64 -> 256x128`).
4. **Theorem 4** — Verbatim primary-source audit across 9 primary PDFs strictly partitioned into `checked_by_calculation` vs. `manual_reading_only` (zero hardcoded `verified=True`/`confirmed=True` booleans). Every printed discrepancy below was checked directly on rendered PDF page images, with convention- and regime-matched verification on Shi et al. (2026) p. 085101-3.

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

### 2.2 Corrected Dreicer Runaway Boundaries & Arbitrary-$(T_e, T_i)$ Form (JD11 Eqs. 27–31)

JD11 **Eq. (27)** is algebraically exact under its stated assumption $T_e = T_i$ (with $E_D = \sqrt{m_e T_e}\nu_{ei}/e$, $\eta = m_e\nu_{ei}/(n e^2)$, $j = B_R/(\mu_0\delta_{\mathrm{SP}})$, $\beta = 2(\rho_s/d_i)^2$, $Z = 1$):

$$\frac{E_R}{E_D} = \frac{2\sqrt{2}}{\beta}\frac{B_R}{B_T}\sqrt{\frac{m_e}{m_i}}\frac{\rho_s}{\delta_{\mathrm{SP}}}.$$

For arbitrary $T_e \neq T_i$ ($Z = 1$, $\beta_{e,R} = 2\mu_0 n_e T_e / B_R^2$, $\beta_{\mathrm{tot},T} = 2\mu_0 n_e(T_e+T_i)/B_T^2 = 2(\rho_s/d_i)^2$), SymPy verifies the exact generalization:

$$\frac{E_R}{E_D} = \sqrt{\frac{2}{\beta_{e,R}}\frac{m_e}{m_i}}\frac{d_i}{\delta} = \frac{2}{\beta_{\mathrm{tot},T}}\frac{B_R}{B_T}\sqrt{\frac{T_e + T_i}{T_e}}\sqrt{\frac{m_e}{m_i}}\frac{\rho_s}{\delta},$$

which reduces to JD11 Eq. (27) when $T_i = T_e$. When $T_i = 7 T_e$ (as in Earth's magnetotail), replacing the $T_e = T_i$ form with the exact formula increases $E_R/E_D$ by $\sqrt{(T_e+T_i)/(2T_e)} = 2.0\times$ (both remain strongly super-Dreicer at $O(10^4)$).

Setting $E_R/E_D = 1$ at $T_e = T_i$ with $\delta_{\mathrm{SP}}/\rho_s = \epsilon\lambda/\sqrt{S}$ (single X-line) and $\delta_j/\rho_s = \epsilon\lambda\sqrt{S_c}/S$ (deep hierarchy) yields:

$$S_{\mathrm{runaway}}^{(1)} = \frac{\epsilon^2 \beta^2}{8}\left(\frac{B_T}{B_R}\right)^2\frac{m_i}{m_e}\lambda^2, \qquad S_{\mathrm{runaway}}^{(\mathrm{multi})} = \frac{\epsilon\beta}{2\sqrt{2}}\frac{B_T}{B_R}\sqrt{\frac{m_i}{m_e}}\sqrt{S_c}\,\lambda.$$

In contrast, JD11 **Eq. (28)** and **Eq. (30)** (visually inspected on PDF pp. 12–13) omit $\epsilon$ and print denominators $128$ and $8\sqrt{2}$ — off by exact factors of **$4\times$** and **$2\times$** relative to $\epsilon = 1/2$! For JD11's illustrative parameters ($\beta = 0.01$, $B_T/B_R = 10$, $m_i/m_e = 1836$, $\epsilon = 1/2$):
- **Single X-line Eq. (29):** exact `S = 0.57375 λ^2` (lies **above** Eq. (5) `0.25 λ^2`), vs. printed `0.14 λ^2` (`0.1434375`, which lies **below** Eq. (5)).
- **Multiple X-line Eq. (31):** exact `S = 0.75746 √S_c λ`, vs. printed `0.38 √S_c λ` (`0.37873`).

### 2.3 Exact Generalized Shi et al. (2026) Collisionality Equivalence

Let $v_{te} = \sqrt{k_v T_e/m_e}$, $\eta/\mu_0 = \alpha_\eta d_e^2/\tau_{ei}$, $\lambda_{\mathrm{mfp}} = v_{te}\tau_{ei}$, $n_e = Z n_i$, $\beta_{e,R} = 2\mu_0 n_e T_e / B_R^2$, $\beta_{i,R} = 2\mu_0 n_i T_i / B_R^2 = (\beta_{e,R}/Z)(T_i/T_e)$, and let $\delta$ denote any (e.g., experimentally measured) current-sheet half-thickness. SymPy proves the exact identity for arbitrary $Z, T_e, T_i, k_v, \alpha_\eta, \delta$:

$$\frac{d_i}{\delta_{\mathrm{SP}}} = \left(\frac{2}{k_v \alpha_\eta^2 Z}\frac{m_i}{m_e \beta_{e,R} S}\right)^{1/4}\left(\frac{\delta}{\delta_{\mathrm{SP}}}\right)^{1/2}\left(\frac{\lambda_{\mathrm{mfp}}}{\delta}\right)^{1/2} = \left(\frac{2}{k_v \alpha_\eta^2 Z^2}\frac{T_i}{T_e}\frac{m_i}{m_e \beta_{i,R} S}\right)^{1/4}\left(\frac{\delta}{\delta_{\mathrm{SP}}}\right)^{1/2}\left(\frac{\lambda_{\mathrm{mfp}}}{\delta}\right)^{1/2}.$$

Two consequences follow immediately:
1. **Regime- and convention-matched audit of Shi et al. (2026), p. 085101-3.** Shi et al. explicitly restrict their relation $d_i/\delta_{\mathrm{SP}} \approx (m_i/4m_e/S)^{1/4}(\lambda_{\mathrm{mfp}}/\delta)^{1/2} \approx (1\text{--}1.5)(\lambda_{\mathrm{mfp}}/\delta)^{1/2}$ to **MRX deuterium plasmas with $T_i = T_e$ and $\beta_i \approx 1$** (where $\beta_{e,R} = \beta_{i,R} \approx 1$). Under the parallel-resistivity collision-time convention $\tau_{ei} = m_e/(n_e e^2 \eta_\parallel) = \tau_e/0.51$ with $\eta = \eta_\perp = \alpha_\eta m_e/(n_e e^2 \tau_{ei})$ ($\alpha_\eta = 1/0.51 \approx 1.96$) and $v_{te} = \sqrt{2 T_e/m_e}$ ($k_v = 2$), the prefactor coefficient is $2/(k_v\alpha_\eta^2) = 0.51^2 = 0.2601$ (matching printed `1/4 = 0.25` to **`1.0%`** in the fourth root!), yielding **`1.57` (`S = 156`, from Shi et al.'s predicted $E'_{\mathrm{SP}} = 0.08$)** to **`1.18` (`S = 500`)** — and **`1.48` to `1.11`** using mean thermal speed $v_{te} = \sqrt{8T_e/(\pi m_e)}$ ($k_v = 8/\pi$). Under Braginskii's perpendicular convention ($\tau_e$, $\alpha_\eta = 1.0$, $k_v = 2$), the coefficient is `1.0` (`2.20` at $S = 156$, `1.65` at $S = 500$, a convention factor of $4^{1/4} = 1.41\times$). Furthermore, because Shi et al. write $\lambda_{\mathrm{mfp}}/\delta$ using the **measured** half-thickness $\delta$ ($\delta/d_e \approx 9$ driven vs. $14$ reference at $t = 334\,\mu\text{s}$), converting from $\delta_{\mathrm{SP}}$ retains the explicit factor $(\delta/\delta_{\mathrm{SP}})^{1/2}$ (e.g., `0.610` at $\delta = 9 d_e$ in our illustrative $\beta_i \approx 1$ MRX point below, where $\lambda_{\mathrm{mfp}}/(9 d_e) = 1.943$ vs. $\lambda_{\mathrm{mfp}}/\delta_{\mathrm{SP}} = 0.723$). **Accordingly, we attribute no numerical error to Shi et al. (2026) p. 085101-3.**
2. **Temperature-ratio and $\beta_{e,R}$ scaling outside MRX.** Because $\lambda_{\mathrm{mfp}}$ and $v_{te}$ depend on $T_e$ rather than $T_i$, the prefactor scales with $\beta_{e,R}^{-1/4}$ (not $\beta_{i,R}^{-1/4}$). For Earth's magnetotail ($T_i = 7 T_e$, $\beta_{e,R} = 0.06040$, $\beta_{i,R} = 0.4228$), using $\beta_{i,R}$ without $(T_i/T_e)^{1/4}$ underestimates the prefactor by $7^{1/4} = 1.6266\times$ (`0.001846` vs. exact `0.003002`). Outside $\beta_{e,R} \approx 1$, the factor $(\beta_{e,R} S)^{-1/4}$ cannot be omitted (e.g., `0.007633` in the CLS17 solar flare and `0.000271` in the solar tachocline under Braginskii $\alpha_\eta = 1, k_v = 2$).

### 2.4 Local Current-Sheet Regime Test for 8 Benchmark Plasmas (`data/phase_diagram_table.csv`)

> **Scope restriction:** The table below evaluates **local current-sheet criteria only** for an idealized Sweet–Parker sheet of half-length $L_{\mathrm{cs}} = \epsilon L$ ($\epsilon = 1/2$, CODATA 2022 constants, NRL $\ln\Lambda$, Braginskii $\eta_\perp$, $S_c = 10^4$, $\lambda_c = 50$) and, whenever $S > S_c$ and $\lambda_k \ge \lambda_c$, the critical inter-plasmoid secondary sheet $\delta_c = \sqrt{S_c}\eta/(\mu_0 v_A)$. A sheet can cross kinetic or Dreicer thresholds after most magnetic energy has already been released; **no global "main-phase validity" label is assigned** without bounding the magnetic energy released before vs. after the transition for a defined natural event class.

**One justified kinetic scale per field geometry** (JD11 Sec. II, Eq. (6); Shi26 p. 085101-1) is used consistently for $\lambda_k = L/k_{\mathrm{geom}}$, $\delta_{\mathrm{SP}}/k_{\mathrm{geom}}$, and $\delta_c/k_{\mathrm{geom}}$:
- **Antiparallel** ($B_T = B_R$): $k_{\mathrm{geom}} = d_i$.
- **Guide field** ($B_T/B_R \in [10, 100]$): $k_{\mathrm{geom}} = \rho_s = \sqrt{(T_e+T_i)m_i}/(Ze B_T)$.

**Dreicer limit enforced in both global and applicable secondary sheets** via $E_R/E_D < 1$ (using the exact arbitrary-$(T_e, T_i)$ generalization of JD11 Eq. (24)–(25)):

| Plasma (geometry, $k_{\mathrm{geom}}$) | $T_i/T_e$ | $\beta_{e,R}$ | $S$ | $\delta_{\mathrm{SP}}/k_{\mathrm{geom}}$ | $\delta_c/k_{\mathrm{geom}}$ | $E_{R,\mathrm{SP}}/E_D$ | $E_{R,\mathrm{crit}}/E_D$ | Shi26 fac ($\beta_{e,R}$) | Local breakdown modes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Solar Flare, CLS17 (antipar., $d_i$) | `1.0` | `2.42e-03` | `2.24e+14` | `4.82e-01` | `3.22e-06` | `1.39e+00` | `2.08e+05` | `7.63e-03` | `SP_kinetic;SP_Dreicer;sec_kinetic;sec_Dreicer` |
| Solar Corona, JD11 (guide, $\rho_s$) | `1.0` | `2.01e-02` | `1.26e+13` | `1.38e+01` | `3.90e-04` | `1.19e+00` | `4.20e+04` | `9.23e-03` | `SP_Dreicer;sec_kinetic;sec_Dreicer` |
| Solar Chromosphere, JD11 (guide, $\rho_s$) | `1.0` | `5.03e-03` | `3.20e+08` | `5.47e+04` | `3.06e+02` | `1.20e-03` | `2.14e-01` | `1.84e-01` | `none` *(local coll. & sub-Dreicer)* |
| Solar Tachocline, JD11 (guide, $\rho_s$) | `1.0` | `8.05e+08` | `4.22e+08` | `1.19e+05` | `5.80e+02` | `3.44e-15` | `7.06e-13` | `2.71e-04` | `none` *(local coll. & sub-Dreicer)* |
| Magnetotail Substorm, CLS17 (antipar., $d_i$) | **`7.0`** | `6.04e-02` | `3.74e+14` | `3.43e-06` | `1.77e-11` | `3.91e+04` | `7.57e+09` | `3.00e-03` | `SP_kinetic;SP_Dreicer;sec_kinetic;sec_Dreicer` |
| MAST Sawtooth, CLS17 (guide, $\rho_s$, D$^+$) | `1.0` | `2.69e+02` | `7.56e+04` | `4.50e-02` | `1.64e-02` | `1.44e-01` | `3.95e-01` | `1.16e-01` | `SP_kinetic` *($\lambda_{\rho_s}=24.8<\lambda_c$)* |
| ITER Sawtooth, JD11 (guide, $\rho_s$, D$^+$) | `1.0` | `2.87e+02` | `3.17e+08` | `2.06e-02` | `1.16e-04` | `3.95e-01` | `7.03e+01` | `1.42e-02` | `SP_kinetic;sec_kinetic;sec_Dreicer` |
| MRX Driven, Shi26* (antipar., $d_i$, D$^+$) | `1.0` | `1.01e+00` | `4.84e+01` | `3.99e-01` | `5.74e+00` | `5.83e-02` | `4.06e-03` | `2.95e+00` | `SP_kinetic` *(secondary N/A, $S<S_c$)* |

*\*Illustrative $\beta_e = \beta_i = 1.007$ point matching Shi et al.'s stated $T_i = T_e$, $\beta_i \approx 1$, $\eta_\perp = 107.4\,\mu\Omega\cdot\text{m}$ (vs. printed $100\,\mu\Omega\cdot\text{m}$) at $n_e = 2\times 10^{19}\,\text{m}^{-3}$, $T_e = 4.5\,\text{eV}$, $B_R = B_T = 6\,\text{mT}$, $L = 0.4\,\text{m}$, $\epsilon = 0.5$ (not all individual device parameters are printed in Shi26). Note also for Solar Chromosphere that $E_{R,\mathrm{crit}}/E_D = 0.214$ is sub-Dreicer under JD11 Eq. (24) but sits near kinetic runaway onset ($\sim 0.2 E_D$), and JD11 notes weak neutral effects; Solar Tachocline has modest Debye number $N_D = 15.4$ ($\ln\Lambda = 2.82$).*

**Local-sheet answer to PC-1306:** An idealized local uniform-resistivity sheet stays collisional and sub-Dreicer only where $\delta_{\mathrm{SP}} > k_{\mathrm{geom}}$ and $E_{R,\mathrm{SP}} < E_D$, and (when $S > S_c$ and $\lambda_k \ge \lambda_c$) additionally $\delta_c > k_{\mathrm{geom}}$ and $E_{R,\mathrm{crit}} < E_D$. Among the 8 benchmark parameter sets, only **Solar Chromosphere** and **Solar Tachocline** satisfy all applicable local inequalities (`local_uniform_mhd_consistent = True`); **Solar Corona** passes $\delta_{\mathrm{SP}}/\rho_s = 13.8 > 1$ yet fails **global SP Dreicer** ($E_{R,\mathrm{SP}}/E_D = 1.19$) as well as both secondary-sheet tests ($\delta_c/\rho_s = 3.90\times 10^{-4}$, $E_{R,\mathrm{crit}}/E_D = 4.20\times 10^4$). Translating these local necessary conditions into a verdict about the *main phase* of magnetic energy release in any natural event class requires bounding the magnetic energy released before vs. after crossing the threshold, which remains open.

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
  - Pure resistive MHD ($d_i = 0$): out-of-plane field $B_{z,\max} = 0$ **identically**. Because `solver/mhd2d.cpp` line 888 (`if (erec_ohm > max_erec_ohm) max_erec_ohm = erec_ohm;`) omits the `step > 0` guard used for `max_erec_fd`, the high-resistivity runs $\eta = 0.04$ (`S = 157.1`) and $\eta = 0.02$ (`S = 314.2`) never exceed their $t = 0$ initial condition $\eta |j_X(0)| = 2.843968\,\eta$ (`0.11376` and `0.05688`, respectively). Dropping those two $t=0$-contaminated points (and withdrawing the prior 6-point fit `-0.6454`), the **4-point dynamical peak fit** ($\eta \le 0.01$, $S \in [628.3, 5026.5]$, all exceeding $t=0$) gives $E'_{\mathrm{ohm}} \propto S^{-0.4722}$ ($R^2 = 0.9959$; $t=14$ end-value 4-point fit $-0.4749$, $R^2 = 0.9961$; 6-point $t=14$ end-value fit across all $\eta$ gives $-0.3969$, $R^2 = 0.9791$), and the **3-point thin-sheet fit** ($S \in \{1256.6, 2513.3, 5026.5\}$) gives $E'_{\mathrm{ohm}} \propto S^{-0.4894}$ ($R^2 = 0.9925$) and $\delta_{\min} \propto S^{-0.5106}$ — matching Sweet–Parker $S^{-1/2}$ within `2.1%`!
  - **1D midplane flux-range peak rate ratios** (`max_x psi(x,0) - min_x psi(x,0)` per unit time over $t \in [0, 14]$ at `128x64`; **not** clean physical reconnection-rate ratios — see 2D audit below):
    - $\eta = 0.005$ ($S = 1256.6$): $d_i = 0 \to 0.01998$; $d_i = 0.15 \to 0.02356$ (`1.18x`, $B_{z,\max}=0.0619$); $d_i = 0.30 \to 0.03852$ (`1.93x`, $B_{z,\max}=0.1039$); $d_i = 0.50 \to 0.11270$ (**`5.6395x`** midplane flux-range peak ratio at $t = 13.563$, $B_{z,\max} = 0.2162$, energy-budget err `2.64e-09`).
    - $\eta = 0.0025$ ($S = 2513.3$): $d_i = 0 \to 0.01513$; $d_i = 0.30 \to 0.07640$ (**`5.0504x`** midplane flux-range peak ratio at $t = 14.0$, $B_{z,\max} = 0.1612$).
  - **Withdrawal of the $\eta = 0.02$ Ohmic coincidence claim (`data/mhd_ohmic_audit.csv`, Slurm `64089892` / `64090475`):** The earlier claim that at $\eta = 0.02$ the Ohmic peaks coincide across $d_i$ (`0.05688`) is **withdrawn** — `0.056879` is purely the $t = 0$ initial condition $\eta |j_X(0)| = 0.02 \times 2.843968$ (and $\eta = 0.04$'s `0.113759` is exactly its double). Moreover, $\delta_{\mathrm{SP}} = L/\sqrt{S} = 0.3545$ is **smaller** than $d_i = 0.50$ (only exceeding $d_i = 0.15, 0.30$). Across $d_i \in \{0, 0.15, 0.30, 0.50\}$, $\eta |j_X|$ immediately drops after the first diagnostic step (`t = 0.099–0.100`), reaches a minimum, and finishes at distinctly different $t = 14$ values (`0.03746` at $d_i = 0$ vs. `0.05139` at $d_i = 0.50$), matching the divergence in `e_rec_fd_peak` (`0.02639` at `dt = 0.005`, `0.02640` at original `dt = 0.008`, vs. `0.04333` at $d_i = 0.50$):

  | Run (`η, d_i`) | $\delta_{\mathrm{SP}}$ | $\eta\|j_X(0)\|$ | Step-1 (`t`) | Min (`t`) | End (`t=14`) | Peak (`t`) | Exceeded `t=0`? | $E'_{\mathrm{fd,pk}}$ |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | `eta0.04_di0` | `0.5013` | `0.11376` | `0.10708` (`0.096`) | `0.04350` (`14.0`) | `0.04350` | `0.11376` (`0.0`) | `False` | `0.02448` |
  | `eta0.02_di0` | `0.3545` | `0.05688` | `0.05505` (`0.100`) | `0.03529` (`6.80`) | `0.03746` | `0.05688` (`0.0`) | `False` | `0.02639` |
  | `eta0.02_di0.15` | `0.3545` | `0.05688` | `0.05506` (`0.100`) | `0.03596` (`6.50`) | `0.03886` | `0.05688` (`0.0`) | `False` | `0.02794` |
  | `eta0.02_di0.30` | `0.3545` | `0.05688` | `0.05509` (`0.099`) | `0.03779` (`5.84`) | `0.04287` | `0.05688` (`0.0`) | `False` | `0.03250` |
  | `eta0.02_di0.50` | `0.3545` | `0.05688` | `0.05514` (`0.099`) | `0.04141` (`4.75`) | `0.05139` | `0.05688` (`0.0`) | `False` | `0.04333` |
  | `eta0.01_di0` | `0.2507` | `0.02844` | `0.02799` (`0.096`) | `0.02361` (`3.17`) | `0.03012` | `0.03012` (`14.0`) | `True` | `0.02420` |
  | `eta0.005_di0` | `0.1772` | `0.01422` | `0.01411` (`0.096`) | `0.01343` (`1.54`) | `0.02271` | `0.02271` (`14.0`) | `True` | `0.01998` |
  | `eta0.0025_di0` | `0.1253` | `0.00711` | `0.00708` (`0.096`) | `0.00700` (`0.77`) | `0.01536` | `0.01537` (`13.5`) | `True` | `0.01513` |
  | `eta0.00125_di0` | `0.0886` | `0.00356` | `0.00355` (`0.100`) | `0.00354` (`0.40`) | `0.01145` | `0.01152` (`13.0`) | `True` | `0.01092` |
- **2D critical-point tracking, Hessian classification, X–O connectivity, local induction balance & refinement (`data/mhd_hall_2d_diag.csv`, `solver/mhd2d.cpp --track-2d`, Slurm `64069834`):**
  Every snapshot locates critical points $\nabla\psi = 0$ via spectral Newton–Raphson (max $|\nabla\psi| \le 9.2\times 10^{-13}$), classifies each via the exact 2D Hessian (`det H < 0` $\Rightarrow$ `SADDLE`/`X`; `det H > 0, tr H < 0` $\Rightarrow$ `MAX`/`O_max`), tests unstable-eigenvector gradient-flow connectivity from $X_0$ to $O_0$, and measures the exact `2/3`-dealiasing local induction-balance residual $r_{\mathrm{ind}} = \partial_t\psi - \eta j$ at $X_0$ (which vanishes identically in continuous PDEs at $\nabla\psi = 0$):

  | Run (`nx×ny, η, d_i`) | Peak midplane `(min/max)` | Peak $E'_{\mathrm{fd,mid}}$ | $\eta|j(X_0)|_{\mathrm{pk}}$ | $\eta\Delta j_{\mathrm{pk}}$ | $\Delta(\partial_t\psi)_{\mathrm{pk}}$ | $\max|r_{\mathrm{ind}}|/|\eta j(X_0)|$ | `conn_both_O0` ($t_{\mathrm{end}}$) |
  |---|---|---:|---:|---:|---:|---:|---:|
  | `feat_e005_di0_128` | `SADDLE/MAX` | `0.01998` | `0.02271` | `0.01968` | `0.02000` | `1.80e-02` | `1` |
  | `feat_e005_di050_128` | **`SADDLE/SADDLE`** | `0.11270` | `0.02462` | `0.02524` | `0.11274` | **`3.81e+00`** | `0` |
  | `feat_e005_di0_256` | `SADDLE/MAX` | `0.01998` | `0.02310` | `0.01998` | `0.01998` | `3.98e-05` | `1` |
  | `feat_e005_di050_256` | `SADDLE/MAX` | `0.10217` | `0.04539` | `0.03069` | `0.10302` | **`1.32e+00`** | `0` |
  | `feat_e0025_di0_128` | `SADDLE/MAX` | `0.01513` | `0.01537` | `0.01404` | `0.01513` | `9.25e-02` | `0`* |
  | `feat_e0025_di030_128` | `SADDLE/MAX` | `0.07640` | `0.01441` | `0.01634` | `0.08131` | **`4.52e+00`** | `0` |
  | `feat_e0025_di0_256` | `SADDLE/MAX` | `0.01507` | `0.01668` | `0.01503` | `0.01507` | `1.78e-03` | `0`* |
  | `feat_e0025_di030_256` | `SADDLE/MAX` | **`0.04564`** | `0.02457` | `0.02218` | `0.02850` | **`4.20e-01`** | `0` |
  | `res_e010_di0_128` | `SADDLE/MAX` | `0.01866` | `0.02602` | `0.01872` | `0.01873` | `2.40e-04` | `1` |
  | `res_e010_di040_128` | `SADDLE/MAX` | `0.02770` | `0.03195` | `0.02612` | `0.02781` | `8.61e-02` | `1` |
  | **`res_e010_di0_256`** | `SADDLE/MAX` | `0.01866` | `0.02603` | `0.01873` | `0.01873` | **`2.13e-09`** | **`1`** |
  | **`res_e010_di040_256`** | `SADDLE/MAX` | `0.02763` | `0.03426` | `0.02734` | `0.02774` | **`8.85e-03`** | **`1`** |

  *(`feat_e0025_di0_*` remain clean single `X`/`O_max` pairs, `n_X=1, n_Omax=1, n_Omin=0`; the finite-step gradient walker stopped before reaching `O_0` at weak $|\nabla\psi|$. In `feat_e005_di050_256`, 2 secondary X-points form near $X_0$; in `feat_e0025_di030_256`, $(0,0)$ bifurcates into a secondary `O_max` island flanked by 2 X-points.)*

  **Two key findings from the 2D audit:**
  1. **Honest downgrade of `5.6395x` and `5.0504x`:** At the `128x64` `5.6395x` peak (`t = 13.563`), **both** midplane extrema are 2D saddles (`det H = -3.357` and `-0.1538`), and `2/3`-dealiasing truncation injects $|r_{\mathrm{ind}}| = 0.08947$ (`3.755x` $|\eta j(X_0)|$ at peak; `3.81x` max). At `128x64` for `5.0504x`, $|r_{\mathrm{ind}}| = 0.06416$ (`4.52x` $|\eta j(X_0)|$), and refining to `256x128` drops $E'_{\mathrm{fd,peak}}$ by `1.674x` (`0.07640 -> 0.04564`) while still leaving `42%` (and `132%` for `eta=0.005, di=0.50`) residual. Hence **`5.6395x` and `5.0504x` are strictly ratios of peak changes in the 1D midplane flux range per unit time over $t \in [0, 14]$ at `128x64`, not clean physical reconnection-rate comparisons.**
  2. **Cleanly resolved physical Hall-MHD enhancement (`eta=0.01, w0=0.40, t=10.0, 256x128`):** Comparing `res_e010_di040_256` against `res_e010_di0_256` preserves a single connected `X0`–`O0` pair (`SADDLE/MAX`, `conn_both_O0 = 1`), closes local induction balance to **`2.13e-09`** (`d_i=0`) and **`8.85e-03`** (`0.885%`, `d_i=0.40`, dropped `9.7x` from `8.61%` at `128x64`), matches $d(\psi_{O_0}-\psi_{X_0})/dt$ to midpoint $\Delta(\partial_t\psi)$ within **`8.64e-07`** and to midpoint $\eta\Delta j$ within **`3.88e-04`** (`1.4%`), and yields consistent physical Hall enhancement across all diagnostics: **`1.3162x`** in $\eta|j(X_0)|$, **`1.4597x`** in $\eta(j(O_0)-j(X_0))$, and **`1.4812x`** in $\partial_t(\psi(O_0)-\psi(X_0))$. (Note: a `512x256` `d_i=0.40` attempt at `dt=0.0015` exceeded the explicit RK4 whistler CFL $\propto \Delta x^2$ at `t=0.099`, and `512x256` pure MHD was cancelled after `res_e010_di0_256` reached `2.13e-09`.)
- **Withdrawal of plasmoid-onset / X-point creation claims (`data/mhd_plasmoid.csv`, `data/mhd_plasmoid_controls.csv`, Slurm `64089892` / `64090475`):** We **withdraw** the earlier characterization of the $w_0 = 0.14$ runs as demonstrating plasmoid onset or X-point creation. In `solver/mhd2d.cpp` lines 522–526, `--eps-noise 0.004` adds coherent $m = 2\text{--}10$ harmonics that **seed 8 X-points and 8 O-points directly into $t = 0$**. Re-running all three Lundquist numbers both seeded (`eps_noise = 0.004`) and unseeded (`eps_noise = 0.0`) with full 2D Hessian critical-point tracking and local induction-balance auditing yields:

  | Run (`S, nx×ny, eps_noise`) | 1D `n_xpts` (`t=0 → t=0.1 → end`, max) | 2D Hessian `X` (`t=0 → end`, max) | 2D max `(O_max, O_min)` | `max\|r_ind\|/\|ηj(X_0)\|` | $E'_{\mathrm{fd,pk}}$ | Budget err |
  |---|---|---|---:|---:|---:|---:|
  | `S3142_seeded` (`256×128`, `0.004`) | `8 → 8 → 5` (max `8`, $\Delta=0$) | `8 → 5` (max `8`, $\Delta=0$) | `(8, 0)` | `0.0352` | `0.01414` | `2.61e-09` |
  | `S3142_clean` (`256×128`, `0.0`) | `1 → 1 → 1` (max `1`, $\Delta=0$) | `1 → 1` (max `1`, $\Delta=0$) | `(1, 0)` | `2.38e-04` | `0.00766` | `2.57e-09` |
  | `S12566_seeded` (`512×128`, `0.004`) | `8 → 8 → 7` (max `8`, $\Delta=0$) | `8 → 8` (max `8`, $\Delta=0$) | `(8, 0)` | `0.4247` | `0.02004` | `2.97e-10` |
  | `S12566_clean` (`512×128`, `0.0`) | `1 → 1 → 1` (max `1`, $\Delta=0$) | `1 → 1` (max `1`, $\Delta=0$) | `(1, 0)` | `0.0427` | `0.00488` | `1.98e-10` |
  | `S25133_seeded` (`512×128`, `0.004`) | `8 → 8 → 9` (max `9` at `t=5.2`, $\Delta=+1$) | `8 → 10` (max `10` at `t=5.6`, $\Delta=+2$) | `(9, 1)` | **`1.8776`** | `0.04420` | `1.99e-10` |
  | `S25133_clean` (`512×128`, `0.0`) | `1 → 1 → 1` (max `1`, $\Delta=0$) | `1 → 1` (max `1`, $\Delta=0$) | `(1, 0)` | `0.1636` | `0.00353` | `1.06e-10` |

  *Summary:* At `S = 3142` and `S = 12566`, the reported `8` is purely the seeded initial condition (`S = 3142` coalesces to `5` by `t = 6.9–8.0`; `S = 12566` drops to `7` in 1D / `8` in 2D with `O_max` falling to `7`). All three **unseeded** controls (`eps_noise = 0`) remain strictly at `1` X-point (`1/1/0`) through `t = 8`. At `S = 25133` seeded, a local bifurcation appears at `t = 5.2–5.6` (`O_0` splits into an `O_min` flanked by two saddles, giving `10` 2D saddles / `9` 1D extrema), **but** the `512×128` run exhibits a **`187.8%`** (`1.8776`) `2/3`-dealiasing induction residual at `X_0` (`|r_ind| = 0.00693`), so we do **not** claim these runs demonstrate plasmoid onset or physically resolved secondary X-point creation.

---

## Theorem 4 — Primary-Source Audit (`data/certificates.json`)

Every audit entry is programmatically tagged `checked_by_calculation` (12 entries) or `manual_reading_only` (1 entry) with zero hardcoded `verified=True`/`confirmed=True` booleans. Visual PDF page inspection confirmed every printed equation/typo before flagging (specifically preventing a `gs txtwrite` false positive on ULS10 Eq. (6), where $S_c^{1/2}$ *is* correctly printed on PDF p. 4).

Key verified discrepancies flagged across the 9 primary PDFs:
1. **Comisso & Bhattacharjee (2016), `arXiv:1609.02998v1`, p. 2, Eq. (1.3):** Prints $(1 + P_m)^{+1/4}$ instead of Park–Monticello–White (1984) $(1 + P_m)^{-1/4}$ (`4.0x` error at $P_m = 15$).
2. **Ji & Daughton (2011), `arXiv:1109.0756v1`, pp. 12–13, Eqs. (28)–(31):** Omit $\epsilon$ and carry extra $1/4$ and $1/2$ factors relative to Eq. (27) = 1 at $\epsilon = 1/2$, shifting Eq. (29) from `0.14 λ^2` (below Eq. (5) `0.25 λ^2`) to `0.57375 λ^2` (above Eq. (5)), and Eq. (31) from `0.38 √S_c λ` to `0.75746 √S_c λ`.
3. **Cassak, Liu & Shay (2017), `arXiv:1708.03449v1`, p. 3 Eq. (2.4) & p. 8 Eqs. (3.1),(4.3):** Substorm uses rounded $c_A \simeq 10^6$ m/s vs. exact proton $1.379\times 10^6$ m/s (`E' = 0.0385` vs. printed `0.053`, `37.7%` higher relative to exact); Hesse et al. max of $(\delta/L)\sqrt{1-(\delta/L)^2}$ is exact `0.5` at $1/\sqrt{2}$, not "near 0.4".
4. **Shi et al. (2026), `PRL 136, 085101`, p. 085101-3 & p. 085101-5:** **No numerical error attributed on p. 085101-3:** under Shi et al.'s stated MRX regime ($T_i = T_e$, $\beta_i \approx 1$, D$^+$) and matched conventions ($\tau_{ei} = \tau_e/0.51$, $\alpha_\eta = 1/0.51$, $k_v = 2$), the coefficient is `0.2601` vs. printed `0.25` (`1.0%` in fourth root), giving `1.57` ($S = 156$) to `1.18` ($S = 500$) (`1.48–1.11` for $k_v = 8/\pi$; Braginskii $\alpha_\eta = 1, k_v = 2$ gives `2.20–1.65`, a `1.41x` convention factor), with explicit $(\delta/\delta_{\mathrm{SP}})^{1/2}$ entering when measured $\delta$ ($\delta/d_e = 9$ vs. $14$) replaces $\delta_{\mathrm{SP}}$ and $\beta_{e,R}^{-1/4}$ required outside $\beta_{e,R} \approx 1$ or $T_i = T_e$ (e.g., magnetotail $T_i = 7 T_e$ shifts the prefactor by $7^{1/4} = 1.627$). On p. 085101-5, LHDW power balance $P_{\mathrm{LHDW}} = J_Y D_Y = 1.2$ MW/m$^3$ vs. $P_\Omega = 4$ MW/m$^3$ is exact ($J_Y = 200$ kA/m$^2$, $|\delta n_e|/\langle n_e\rangle = 0.248$), noting the notation typo $\langle\delta E_Y\rangle$ where amplitude $|\delta E_Y|$ is meant.
5. **Loureiro, Schekochihin & Cowley (2007), `arXiv:astro-ph/0703631v2`, p. 3:** Equilibrium $\alpha = 1.3069$, Eq. (15) HFP `0.5674`, and Eq. (19) prefactor `1.6280` are exact; three printed typos on PDF p. 3: missing $\Psi$ in $\Phi = \lambda/f(\xi)$, $C_2^\pm$ printed where $C_1^\pm$ is meant, and $f^2(\xi)$ in Eq. (13)'s dummy integrand.
6. **Liu et al. (2017), `arXiv:1611.07859v1`, pp. 3–4:** Eq. (5) and relativistic PIC numbers closely verified; exact $\alpha_{*,\mathrm{NR}} = \frac{1}{2}\sqrt{\sqrt{89}-9} = 0.3294$ (vs. rounded `0.31`), $R_{0,\mathrm{NR}}^{\max} = 0.2012$ (vs. `0.2`).

**Open question remaining:** Full 3D collisionless kinetic/PIC dynamics with self-consistent anomalous resistivity, electron runaway ($E > E_D$), and large-$S$ ($S \gg 10^5$) coupled radiative-MHD flare evolution remain outside the scope of this partial result.
