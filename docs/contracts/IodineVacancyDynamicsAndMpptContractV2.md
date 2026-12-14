# Iodine Vacancy Dynamics, Local Coupling, Periodic MPPT & Diagnostics Contract (V2)

## 1. Scope, Provenance, and Backward Compatibility

This specification extends [IodineReactionAgingContractV1.md](IodineReactionAgingContractV1.md) (`solarlab.iodine_aging.v1`) with four-species mobile and dynamically generated iodide vacancies ($V_{\mathrm{I}}^+$), online local vacancy-to-carrier lifetime/mobility/interface coupling, periodic maximum-power-point tracking (MPPT) protocols, unified small-signal AC assembly, and spatially resolved minority-carrier transport diagnostics.

- **Architecture & layering boundary**:
  - Variable-step BDF time integration lives in `solarlab.solvers.time.iodine_bdf` (with backward-compatible re-exports in `solarlab.solvers.nonlinear.iodine_1d`).
  - Vacancy space-charge, transport, reaction, local coupling, and conservation constraint `Term` objects live in `solarlab.equations.assembly.iodine_vacancy_terms` and compose onto `SystemLayout` public fields (`n`, `p`, `c_V`, `c_-`).
  - Small-signal AC linearization converges onto `solarlab.equations.assembly.small_signal` (`AssembledACSystem`) for both 3-species static and 4-species mobile/coupled configurations.
  - Upper-layer protocol orchestration lives under `solarlab.experiments.iodine` (`stepping.py`, `probes.py`, `mppt.py`, `diagnostics.py`).
- **Strict static-mode compatibility**: Selecting `vacancy_mode="static"` (default) preserves the 3-species chemical block layout `("iodide", "iodine_atom", "iodine_molecule")`, `IodineAgingProtocol` behavior, and all V1 regression benchmarks to machine precision.
- **Qualification & public-API boundary**: All protocols and diagnostics explicitly emit `scientific_qualification = False`. During the research validation phase, `PublicAPI.json`, declarative YAML tables (`solarlab.experiments.iodine_declarative`), and HTTP server routes (`solarlab_server/routes/iodine.py`) remain unchanged.

---

## 2. Four-Species Mobile Iodide Vacancy Transport (M1)

When `vacancy_mode="mobile"` is enabled in `IodineChemistryDeclaration` / `IodineLayerSpec`, the static `compensating_donor_m3` background is promoted to a fourth mobile chemical species block `iodide_vacancy` ($c_{\mathrm{V}}$, valence $z_{\mathrm{V}} = +1$), expanding the coupled 1D state vector from $3N + 3M$ to $3N + 4M$:

| Index | Block / Species ID | Symbol | Charge Number $z_s$ | Net Stoichiometry Weight $a_{\mathrm{net},s}$ |
|:-----:|:-------------------|:------:|:-------------------:|:---------------------------------------------:|
| 0 | `electron` | $n$ | $-1$ | $0$ |
| 1 | `hole` | $p$ | $+1$ | $0$ |
| 2 | `iodide` | $c_-$ ($\mathrm{I}_i^-$) | $-1$ | $+1$ |
| 3 | `iodine_atom` | $c_0$ ($\mathrm{I}_i^0$) | $0$ | $+1$ |
| 4 | `iodine_molecule` | $c_2$ ($\mathrm{I}_2$) | $0$ | $+2$ |
| 5 | `iodide_vacancy` | $c_{\mathrm{V}}$ ($V_{\mathrm{I}}^+$) | $+1$ | $-1$ |

### 2.1 Governing Electrostatics, Flux, and Boundary Conditions

1. **Poisson space charge**:

$$
-\frac{\partial}{\partial x}\!\left(\varepsilon \frac{\partial \phi}{\partial x}\right) = q\!\left(p - n + N_D^+ - N_A^- + c_{\mathrm{V}} - c_-\right).
$$

2. **Vacancy continuity and Scharfetter–Gummel face flux**:

$$
\frac{\partial c_{\mathrm{V}}}{\partial t} + \frac{\partial \Gamma_{\mathrm{V}}}{\partial x} = S_{\mathrm{V}},
\qquad
\xi_{\mathrm{V},f} = +\frac{\phi_R - \phi_L}{V_T} - \ln \kappa_{\mathrm{V},f},
\qquad
\Gamma_{\mathrm{V},f} = \frac{D_{\mathrm{V},f}}{h_f}\Bigl[B(\xi_{\mathrm{V},f})\,c_{\mathrm{V},L} - B(-\xi_{\mathrm{V},f})\,c_{\mathrm{V},R}\Bigr],
$$

with Arrhenius temperature scaling via `E_a_vacancy_eV`, heterointerface partition ratio $\kappa_{\mathrm{V},f} = K_{\mathrm{part,V},R} / K_{\mathrm{part,V},L} > 0$, optional steric upper bound `vacancy_site_limit_m3` (`BoundedSpeciesMap`), and blocking outer boundaries ($\Gamma_{\mathrm{V}} = 0$ on $\partial\Omega_{\mathrm{chem}}$).
3. **Maxwell total current**: Transient and AC current continuity includes $+q\Gamma_{\mathrm{V}}$ alongside electronic, iodide, and displacement currents on every interior face.
4. **Pure-M1 closed-system invariants**: When dynamic vacancy generation is inactive ($S_{\mathrm{V}} \equiv 0$) and outer iodine loss is closed, steady-state assembly enforces two independent integral constraints: constant elemental iodine $M_{\mathrm{I}} = \int (c_- + c_0 + 2c_2)\;\mathrm{d}x$ and constant vacancy inventory $M_{\mathrm{V}} = \int c_{\mathrm{V}}\;\mathrm{d}x$.

---

## 3. Dynamic Vacancy Generation Kinetics and Signed Conservation (M2)

`CANONICAL_IODINE_VACANCY_NETWORK` (`solarlab.physics.chemistry.stoichiometry`) extends the V1 5-reaction network with two vacancy-creating channels ($R_f, R_g$) in `solarlab.physics.chemistry.iodine_kinetics`:

1. **Channel $(f)$ — Frenkel pair generation/recombination** ($I_{\mathrm{I}}^{\times} \rightleftharpoons V_{\mathrm{I}}^+ + \mathrm{I}_i^-$, column $\nu_f = [0, 0, +1, 0, 0, +1]^{\top}$):

$$
R_f^{\mathrm{net}} = k_f\,f_{\mathrm{REDR}}(n, p)\,\Lambda_{\mathrm{lat}}(c_{\mathrm{V}}) - k_{-f}\,c_{\mathrm{V}}\,c_-,
\qquad
f_{\mathrm{REDR}}(n, p) = \left(\frac{np + n_{\mathrm{ref}}^2}{n_i^2 + n_{\mathrm{ref}}^2}\right)^{\gamma_{\mathrm{REDR}}},
$$

where $\Lambda_{\mathrm{lat}}(c_{\mathrm{V}}) = N_{\mathrm{lat}} - c_{\mathrm{V}}$ under `frenkel_lattice_closure="finite_site_depletion"` or $N_{\mathrm{lat}}$ under `"dilute_constant_lattice"`, with REDR exponent $\gamma_{\mathrm{REDR}} \in [0, 4]$ (`frenkel_redr_exponent`) and crossover reference density $n_{\mathrm{ref}} > 0$ (`frenkel_redr_reference_m3`). At dark thermal equilibrium ($np = n_i^2$), $f_{\mathrm{REDR}} \equiv 1$ identically.
2. **Channel $(g)$ — Hole oxidation of lattice iodide** ($I_{\mathrm{I}}^{\times} + h^+ \rightleftharpoons V_{\mathrm{I}}^+ + \mathrm{I}^0$, column $\nu_g = [0, -1, 0, +1, 0, +1]^{\top}$):

$$
R_g^{\mathrm{net}} = k_g\,\Lambda_{\mathrm{lat}}(c_{\mathrm{V}})\,p - k_{-g}\,c_{\mathrm{V}}\,c_0.
$$

Under `thermodynamic_mode="wegscheider_detailed_balance"`, cyclic consistency ($R_g = R_f + R_a$) fixes the reverse rate constant automatically (unless explicitly validated):

$$
\frac{k_g\,N_{\mathrm{lat}}}{k_{-g}} = K_{\mathrm{Fr}}\,\frac{k_a}{k_b},
\qquad
K_{\mathrm{Fr}} = \frac{k_f\,N_{\mathrm{lat}}}{k_{-f}},
$$

guaranteeing $R_f^{\mathrm{net}} = R_g^{\mathrm{net}} = 0$ to machine precision at dark $0\;\mathrm{V}$ equilibrium.

### 3.1 Exact Signed Net-Stoichiometry Conservation

Both new columns satisfy local charge neutrality ($z^{\top}\nu_f = z^{\top}\nu_g = 0$) and the signed net-stoichiometry nullspace invariant $a_{\mathrm{net}}^{\top}\nu_k = 0$ for all $k \in \{a, \dots, g\}$ with $a_{\mathrm{net}} = [0, 0, +1, +1, +2, -1]^{\top}$:

$$
\mathcal{C}_{\mathrm{net}}(t) = \int_{\Omega_{\mathrm{chem}}} \left(c_- + c_0 + 2c_2 - c_{\mathrm{V}}\right)\mathrm{d}x + M_{\mathrm{I,esc}}(t) + M_{\mathrm{I,immob}}(t) \equiv M_{\mathrm{I}}(0) - M_{\mathrm{V}}(0).
$$

- When dynamic vacancy generation is active, closed steady-state assembly automatically switches from the two-row pure-M1 constraint to the single-row net-stoichiometry constraint.
- In open-boundary long-horizon BDF integration (`iodine_bdf.py`), seed polishing evaluates the base physical row norm (`include_net_stoich_sum=False`) prior to Newton refinement and triggers whenever $\Delta t \ge 1\;\mathrm{s}$ or the full weighted BDF norm exceeds $1$, maintaining per-step conservation residuals $\lvert\Delta C_{\mathrm{net}}\rvert / M_{\mathrm{I}}(0) \le 10^{-9}$.

---

## 4. Online Local Vacancy Coupling to Carrier Lifetime, Mobility, and Interfaces (M3)

`VacancyCouplingParameters1D` (`solarlab.equations.iodine_1d`) and the corresponding assembly `Term` classes in `solarlab.equations.assembly.iodine_vacancy_terms` couple local $c_{\mathrm{V}}(x, t)$ and $c_-(x, t)$ directly into the coupled nonlinear PDE and `AssembledACSystem` Jacobians:

1. **Bulk vacancy-induced deep-trap SRH (`VacancyCoupledSRHTerm`)**:

$$
\Delta c_{\mathrm{V}}^{\mathrm{ex}}(x) = c_{\mathrm{scale}}\,\ln\!\left(1 + \exp\!\left(\frac{c_{\mathrm{V}}(x) - c_{\mathrm{th}}}{c_{\mathrm{scale}}}\right)\right),
\qquad
\tau_{\{n,p\},\mathrm{eff}}^{-1}(c_{\mathrm{V}}) = \tau_{\{n,p\},0}^{-1} + \sigma_{\{n,p\}}\,v_{\mathrm{th}}\,\gamma_{\mathrm{V}}\,\Delta c_{\mathrm{V}}^{\mathrm{ex}},
$$

assembling exact analytical derivatives with respect to $(\phi, z_n, z_p)$ and cross-Jacobian block $\partial R_{\mathrm{SRH}} / \partial u_{\mathrm{V}}$.
2. **Per-layer Matthiessen ionized-defect mobility scattering**:

$$
\lambda_{\{n,p\},f}(c_-, c_{\mathrm{V}}) = \frac{1}{1 + \alpha_{\{n,p\},f}\,\bar{c}_{\mathrm{sum},f}},
\qquad
\bar{c}_{\mathrm{sum},f} = \frac{(c_- + c_{\mathrm{V}})_L + (c_- + c_{\mathrm{V}})_R}{2},
$$

supporting independent per-layer scattering coefficients (`vacancy_mobility_scatter`, `vacancy_mobility_scatter_n`, `vacancy_mobility_scatter_p`) across both absorber and transport layers (e.g., HTL de-doping mobility loss) with exact face-level cross-derivatives.
3. **Heterointerface vacancy-driven recombination (`IodineInterfaceVacancySRHSpec`)**:

$$
S_{\{n,p\}}(c_{\mathrm{V}}|_{\mathrm{if}}) = S_{\{n,p\},0} + k_{S,\{n,p\}}\,\Delta c_{\mathrm{V}}^{\mathrm{ex}}\!\left(c_{\mathrm{V}}|_{\mathrm{if}}\right),
$$

bound declaratively to adjacent layer pairs `(left_layer_id, right_layer_id)` inside the chemical domain, with full carrier and vacancy cross-Jacobian entries.

When all M3 coupling coefficients are zero, the assembled residual, Jacobian, and AC impedance matrix reduce identically to the M2 system.

---

## 5. Spatially Resolved Carrier Transport Diagnostics (M4a) and Periodic MPPT Protocol (M4b)

### 5.1 Carrier Transport Diagnostics (`solarlab.experiments.iodine.diagnostics`, `solarlab.iodine_diagnostics.v1`)

For any compiled device and `IodineState1D` snapshot, `diagnose_iodine_carrier_transport` computes:

- **Differential inverse lifetimes** at every node: radiative ($\tau_{\mathrm{rad}}^{-1}$), baseline + M3 vacancy-coupled SRH ($\tau_{\mathrm{SRH}}^{-1}$), Auger ($\tau_{\mathrm{Auger}}^{-1}$), quasi-steady-state iodine redox ($\tau_{\mathrm{redox}}^{-1} = \partial(-S_p)/\partial p|_{\mathrm{qss}}$ and electron counterpart), and effective lifetime $\tau_{\mathrm{eff}}^{-1} = \tau_{\mathrm{rad}}^{-1} + \tau_{\mathrm{SRH}}^{-1} + \tau_{\mathrm{Auger}}^{-1} + \tau_{\mathrm{redox}}^{-1}$ for electrons, holes, and the local minority carrier.
- **Effective transport lengths**: $L_D(x) = \sqrt{D_{\mathrm{eff}}(x)\;\tau_{\mathrm{eff}}(x)}$ and $L_{\mathrm{drift}}(x) = \mu_{\mathrm{eff}}(x)\;\lvert E(x)\rvert\;\tau_{\mathrm{eff}}(x)$, together with dimensionless ratios $L_D / d$ and $L_{\mathrm{drift}} / d$ and per-layer / absorber-weighted summaries (`IodineLayerTransportSummary`) incorporating M3 Matthiessen mobility retention without cross-layer smearing.
- **Channel-resolved recombination currents** (`IodineRecombinationCurrents`): $J_{\mathrm{rad}}$, $J_{\mathrm{SRH},0}$, $\Delta J_{\mathrm{SRH,vac}}$, $J_{\mathrm{Auger}}$, $J_{\mathrm{redox}}$, $J_{\mathrm{if}}$, and contact leakage, verified against exact interior finite-volume electron/hole continuity closure.
- **Optional EIS summary (`summarize_iodine_impedance`)**: extracts $R_{\mathrm{DC}}$, $R_{\mathrm{HF}}$, $C_{\mathrm{HF}}$, $C_{\mathrm{LF}}$, Maxwell spread, and linear backward error from `IodineImpedanceResult`.
- Both `IodineAgingProtocol` and `IodineMPPTProtocol` accept optional `collect_diagnostics: bool = False` (default `False` preserves existing protocol digests).

### 5.2 Periodic MPPT + External-Circuit Aging Protocol (`solarlab.experiments.iodine.mppt`, `solarlab.iodine_mppt.v1`)

`run_iodine_mppt_protocol` orchestrates piecewise closed-loop MPPT tracking and periodic $J\text{-}V$ checkpoints across 3-species and 4-species compiled devices without altering core drift-diffusion contact boundaries:

1. **Piecewise MPP tracking**: At each tracking sub-interval $[t_k, t_k + \Delta t_{\mathrm{track}}]$, `find_frozen_chemistry_mpp` solves `solve_frozen_chemistry_electronic_1d` with coarse bracketing + golden-section refinement and optional `ExternalCircuitProtocol` (`solarlab.experiments.external_circuit`) to determine $(V_{\mathrm{mp,term}}, J_{\mathrm{mp}}, P_{\max})$ and sets junction voltage $V_{\mathrm{junc},k} = V_{\mathrm{mp,term},k} + J_{\mathrm{mp},k}\;R_s(t_k)$ for BDF integration via `solarlab.experiments.iodine.stepping`.
2. **Protocol-level external resistance and state-coupled optical retention laws**: Optional `external_circuit_law(IodineExternalCircuitContext) -> ExternalCircuitProtocol` couples series/shunt resistance evolution — such as linear or threshold-nucleation contact corrosion $R_s(L_{\mathrm{I}})$ — consistently to both MPPT junction bias and periodic external $J\text{-}V$ metrics while keeping PDE contact equations uncontaminated. Symmetrically, optional `generation_law(IodineExternalCircuitContext) -> float` provides a multiplicative state-coupled optical generation retention factor $G_{\mathrm{eff}}(L_{\mathrm{I}}) \ge 0$ (such as stoichiometric or threshold-nucleation phase bleaching) that composes with `generation_scale` / `generation_fn(t)` during MPPT tracking and with `probe.generation_scale` at periodic $J\text{-}V$ checkpoints; when omitted (`None`), protocol digests and all trajectories remain identically unchanged.
3. **Checkpoint probing & state propagation**: Each cycle evaluates frozen-chemistry and/or dynamic-scan forward/reverse $J\text{-}V$ (`IodineProbeSpec`). By default `propagate_probe_state=False` enforces non-destructive `0-ULP` checkpoint probing; setting `propagate_probe_state=True` feeds the post-scan state into the next MPPT cycle to audit cumulative scan-induced stress.

---

## 6. Normative Verification Suites

The invariants in Sections 2–5 are enforced by five dedicated integration test suites alongside SolarLab's CI architecture, typing, and lint gates:

| Suite | Covered Contract Requirements |
|:------|:------------------------------|
| `tests/integration/test_iodine_mppt_and_bdf_phase1.py` | M0.5 BDF relocation parity, local elapsed-time ULP invariance, M4b MPPT tracking convergence, external $R_s(t)$ coupling, conservation $< 10^{-9}$ |
| `tests/integration/test_iodine_mobile_vacancy_m1.py` | Static-mode machine parity, $D_{\mathrm{V}} \to 0$ convergence, $0\;\mathrm{V}$ equilibrium zero flux, FD Jacobian $< 10^{-7}$, Maxwell current uniformity, `AssembledACSystem` parity, zero-change `mppt.py` 4-species compatibility |
| `tests/integration/test_iodine_dynamic_vacancy_m2.py` | Wegscheider detailed balance ($R_f = R_g = 0$ at $0\;\mathrm{V}$), REDR derivatives, signed net-stoichiometry conservation $< 10^{-10}$, closed recovery & open-boundary long-horizon seed polish |
| `tests/integration/test_iodine_vacancy_coupling_m3.py` | Zero-coupling reduction to M2, full cross-Jacobian FD verification (bulk SRH, Matthiessen mobility, interface $S_{\mathrm{if}}$), `AssembledACSystem` backward error and Maxwell divergence |
| `tests/integration/test_iodine_diagnostics_m4a.py` | Node-resolved $\tau_{\mathrm{eff}}(x)$, $L_D/d$, $L_{\mathrm{drift}}/d$, finite-volume continuity closure of channel recombination currents, EIS summary extraction, protocol integration |
