# From transformer condition monitoring to grid adequacy: verification of a coupled electrothermal reliability research workflow

**Abhijith Sivaprasadan, MIET**

Independent research | GridTherm v0.7.0 | Evidence review: 20 December 2026

Working research manuscript. AI-assisted implementation and writing; human scientific review required. Not submitted or peer reviewed; not an operational rating study.

## Abstract

Resource adequacy assessments increasingly need to account for thermally limited network components, distributed flexibility and correlated equipment outages. We develop and qualify a modular research workflow spanning retrospective transformer condition estimation, constrained distribution-network operation and probabilistic adequacy. A reduced transformer model and controlled sensing study are examined on previously available 2023–2024 thermal and clamping-force measurements; these experiments establish predictive and numerical properties rather than independent physical validation. A balanced CIGRE medium-voltage reconstruction couples AC operating limits, dynamic thermal states, renewable generation and storage to chronological availability simulations. A signed-injection seed-recovery strategy increases feasible stress cases from 77 to 110 out of 126, yet increases mean expected energy not served (EENS) by 1.25% in four paired years. Exact finite-horizon Markov conditioning reduces standard error for a severe-outage-duration contribution by 11.21-fold at equal sample counts, without improving overall EENS precision in a 16-year network pilot. In a separate reduced RTS-GMLC model, the investigator's external PRAS 0.9.0 execution, supported by audited archived outputs, found all twelve matched EUE/LOLE comparisons within three combined standard errors at 4,096 annual samples per configuration. An initial discrepancy at lower sample counts is retained. Exact analytical capacity-credit examples show that a 400 MW hypothetical wind addition has EUE-based effective load-carrying capability of 20.80–24.55 MW across two stressed load levels for the fixed source profile. Distribution-network capacity sensitivities expose both location dependence and nonmonotone heuristic firm-injection curves. These results emphasise the distinction between numerical verification, statistical screening, dispatch performance and physical validation; they do not establish certified operating limits or general resource accreditation.

**Keywords:** transformer thermal dynamics; AC power flow; resource adequacy; chronological rare-event sampling; capacity credit; reproducibility; distribution flexibility.

## 1. Introduction and research questions

Power-system flexibility can improve service during high demand and network contingencies, but a capacity or reliability benefit inferred from a simplified dispatch model may not survive AC constraints, thermal memory or resource uncertainty. This study asks: (i) how well do reduced condition-monitoring models represent the available measured transformer trajectories; (ii) how do alternative feasible allocation and storage policies alter estimated shortages; (iii) can a precisely defined rare-event law reduce statistical uncertainty; and (iv) can independent mathematical and software benchmarks separate modelling assumptions from implementation error? A fifth question concerns whether monotone, bracketed capacity-value estimates can be defended under an explicitly chosen reliability metric.

GridTherm is a cumulative software and numerical experiment suite rather than a single validated physical model. Its contribution is a documented integration and verification workflow and the counterexamples found while qualifying it. We do not claim new fundamental power-flow, Markov-chain or capacity-credit theory. A formal literature novelty assessment and prospective independent physical data study are outside the demonstrated evidence.

## 2. Data and model boundaries

### 2.1 Measured transformer experiments

The 2023 transient supplement associated with Madshaven et al. [1] contains 15,841 minute records. The 2024 SINTEF dataset [2,3] contains 8,592 recorded hourly timestamps, 192 absent timestamps relative to a complete leap year, and 1,162 missing force observations. The latter are not filled with fictitious observations. The datasets were separately calibrated; equipment identity and electrical-channel conventions across years remain unconfirmed. The raw annual current is an effective covariate and the 40 A scale used in the regression is not an equipment rating. No real failure probabilities are derived from force or temperature observations.

### 2.2 Synthetic distribution-system experiment

The CIGRE MV reconstruction follows the native pandapower 3.3.0 source [5]: 15 buses, two 25 MVA 110/20 kV transformers and 15 AC lines. The balanced steady-state formulation retains phase shifts, shunts and open-ended line charging. Weather, asset rates, demand, renewable profiles, battery parameters and thermal limits are synthetic or model-specific, not calibrated field estimates. Hourly dispatch uses 720 h warm-up and 8,760 scored hours. The nominal storage policy uses two 1 MW/3 MWh devices at buses 5 and 10, each with a 1.2 MVA inverter and 95% charge and discharge efficiency. Topology changes follow a prescribed restoration rule, not a protection or switching-feasibility study.

### 2.3 Bulk-system adequacy benchmark

RTS-GMLC [6], commit `3ece0d3725c844056132393ee252b3083dd4eab4`, is treated as a separate adequacy benchmark. Retained inputs are 73 conventional generators (8,076 MW), 80 deterministic hydro/wind/PV profile units, five inter-area AC ties and 8,784 aligned hourly day-ahead samples from 2020. Original peak load is 8,191.84 MW; total load is 37.656 TWh. No storage, CSP, HVDC, scheduled maintenance, hydro forced outages or intraregional electrical constraints are included in this reduced model. The +15% and +25% demand scales are introduced stress scenarios. Inputs are rounded independently by area for the PRAS comparison. They are not forecasts of a real 2026 or 2027 grid. The RTS-GMLC data are credited to DOE/NREL/ALLIANCE; see the data-use notice and rights register.

## 3. Methods

### 3.1 Reduced thermal and mechanical estimation

An effective triangular surrogate has oil temperature $T_o$ and winding proxy $T_w$ governed by

$$\dot T_o=a(T_a-T_o)+g_0 e+g_1 q,\qquad \dot T_w=c(T_o-T_w)+g_2q.$$

Here $e$ denotes an assumed energisation state and $q$ is a squared load proxy. Exact zero-order-hold updates are used in each interval. This surrogate is not a reciprocal energy-conserving finite-capacitance network. A separate generic spring-equilibrium implementation checks mathematical constitutive relations against DynaSpring; the device-specific stiffness and geometry required to reproduce the published transformer remain unavailable. For annual force prediction, measured temperature proxies enter a regression with a causal filtered-oil term; residual uncertainty is modelled with random-walk or mean-reverting alternatives. Temporally withheld evaluations are retrospective development tests, not blind independent data. In controlled sensing, the Gaussian belief risk $R=\min(rp,1-p)$ uses hypothetical missed-event loss ratio $r$ and event probability $p$. Receding finite-horizon dynamic programming compares immediate measurement cost against future expected loss; failed acquisitions count against budget. This is an approximate decision model rather than a physical failure alarm.

### 3.2 Electrothermal operating-point restriction

For energized buses, with consumption-positive complex demand $s$, the reduced AC equation is

$$v=w-Z\overline{s/v}.$$

$w$ denotes the no-load voltage, $Z$ the reduced impedance matrix and division is elementwise. At a solved anchor $v^*,s^*$, define $e=v/v^*-1$, $B=\mathrm{diag}(1/v^*)Z\mathrm{diag}(1/\overline{v^*})$, and $K=B\mathrm{diag}(\overline{s^*})$. The exact centered equation used in the adaptive operating-point restriction is

$$e-K\bar e=-B\overline{\Delta s}+Bh(e)+\epsilon,$$

$$h(e)=\frac{\overline{\Delta s}\bar e-\overline{s^*}\bar e^2}{1+\bar e}.$$

The numerical anchor residual is $\epsilon$. For $\|e\|_\infty\le r<0.5$, the elementwise remainder bound is $(r|\Delta s|+r^2|s^*|)/(1-r)$. The real-linear inverse of the centered map propagates bounds to voltage and both terminal currents; a sufficient contraction and self-mapping condition defines a conservative local feasible restriction. Floating-point verification is not interval arithmetic. The restriction need not contain every feasible operating point and local nonlinear references are not global optima.

Thermal state increments follow exact exponential updates of the assumed oil and winding-gradient steady-state heating models. The synthetic thermal model references loading-guide equations [4]. The network controller uses modeled current, voltage, oil and hot-spot limits and SOC balances, including inward numerical guards. In the annual approximation, ranked load fill and accepted nonlinear feasibility checks replace full intertemporal optimisation. Battery state update is $E_{t+1}=E_t+\eta_cP_c\Delta t-P_d\Delta t/\eta_d$, with bounded energy and inverter apparent power $P^2+Q^2\le S^2$. The Phase A seed search only supplements rejected starting points by testing intermediate load fractions, then ranked feasible increments; it does not prove infeasibility if all trials fail. The reference v0.6.9 policy is retained for later studies.

### 3.3 Chronological reliability and conditional path sampling

For unserved active demand $u_{b,t}$ and hour duration $\Delta t$, annual energy not served is $\sum_{t,b}u_{b,t}\Delta t$, and loss-of-load hours count periods with positive system-wide shortage. EENS/EUE and LOLE are expectations over the defined availability process and policy. Synthetic two-state asset probabilities are derived from specified rates; shared weather induces dependent asset states and alignment with system stress. A finite-state eight-state model comprises weather and two transformer availability states. Asset transitions use preceding weather state. For event $A$ of at least 24 cumulative simultaneous-transformer outage hours in a scored year, define $H_t(k,x)$ as the probability of accumulating at least $k$ further event hours starting at state $x$ and time $t$.

$$H_t(k,x)=\sum_yP_{xy}H_{t+1}(\max(0,k-c_t(x)),y).$$

The terminal and zero-count boundary conditions are explicit. $c_t$ excludes warm-up. With target initial distribution $\pi$, event probability is $p_A=\pi H_0(24)$. The conditional transition law for the event stratum is proportional to $P_{xy}H_{t+1}$, and for the complement uses $1-H_{t+1}$. Conditional initial draws are weighted accordingly. The accumulated log-density ratio telescopes to the stratum probability; a separate forward count recursion checks the backward calculation. Non-tilted conditional line transitions and Gaussian innovations retain their specified laws, and the controller observes only causal inputs. For metric $Y$, fixed-allocation stratification yields

$$\hat\mu=(1-p_A)\bar Y_{\neg A}+p_A\bar Y_A,\qquad \widehat{\mathrm{Var}}(\hat\mu)=\frac{(1-p_A)^2s_{\neg A}^2}{n_{\neg A}}+\frac{p_A^2s_A^2}{n_A}.$$

The target event probability is known from the analytical model, not estimated by deliberate oversampling. Sampled event duration and total network shortages are distinct estimands.

### 3.4 Independent adequacy reference

For conventional generator $i$ with capacity $P_i$, the stationary unavailable probability is $q_i=\mathrm{MTTR}_i/(\mathrm{MTTF}_i+\mathrm{MTTR}_i)$. Independent unit capacity distributions are convolved exactly on integer MW support. For net demand $d_t$ and available total capacity $C$,

$$\mathrm{EUE}=\sum_t\mathbb E[(d_t-C)^+]\Delta t,\qquad \mathrm{LOLE}=\sum_t\Pr(C<d_t)\Delta t.$$

These expectations need no assumption of independent hourly states. Chronological Monte Carlo generates stationary two-state runs with exact sampled transition probabilities. For three-area lossless transport the minimum total unserved power equals the maximum deficient cut, including the empty and complete region sets:

$$U=\max_{S\subseteq V}\left[\sum_{i\in S}(D_i-G_i)-\sum_{e\in\delta(S)}F_e\right]^+.$$

An independent LP cross-check tests this formula and the isolation/copperplate bounds. The Julia PRAS 0.9.0 comparison uses the same rounded profiles, rates and topology reduction, not the native PRAS RTS example model. For independent MC means, the screening statistic is $z=(\hat R_{\rm PRAS}-\hat R_{\rm GT})/\sqrt{SE_{\rm PRAS}^2+SE_{\rm GT}^2}$. The threshold $|z|\le3$ is a numerical/statistical screen, not an equivalence test or a confidence guarantee for very rare shortages. Zero estimated variance does not imply zero true risk.

### 3.5 Capacity value

For risk functional $R(D,C)$ and added candidate $X$, EFC solves $R(D,C+f)=R(D,C+X)$; ELCC solves $R(D+x,C+X)=R(D,C)$. The scalar $x$ is constant additional demand over the profile year; in the CIGRE locational study it is placed at a single bus with reactive demand $Q=0.25P$. Copperplate EUE is continuous piecewise linear in additive demand or firm supply. A bracketed root is used; for step-valued LOLE, report an integer crossing bracket instead of implying exact equality. In distribution simulations, interpolation is performed only on a tested monotone, bracketed mean risk curve. Paired bootstrap resampling uses whole matched annual trajectories; non-bracketed resamples are reported and not silently extrapolated. A separate dedicated backup comparator serves $\min(k,u_{b,t})$ on the frozen grid trajectory, optionally requiring bus energisation. It is necessarily non-increasing in risk as $k$ increases, but is not AC grid injection, and ideal island-capable backup is not a validated grid-forming system.

## 4. Results

### 4.1 Retrospective monitoring and controlled sensing

Removing the weakly identified thermal feedback from the 2023 coupled model reduces the local Jacobian condition number from approximately 211,562 to 53.9 without material change in its last-72-hour development RMSE (oil 2.913 K, LV proxy 1.917 K). This demonstrates numerical conditioning rather than physical identifiability. In the separate annual model the October–December conditional temperature replay RMSE is 1.049/0.642/0.802/0.951 K for top oil, bottom oil, HV mid and LV mid respectively. Force regression suffers substantial final-quarter bias (+4.186 kN). At 24 h, correlated innovations with previous-month scaling yield 88.8% mean marginal coverage for nominal 90% intervals; at 168 h coverage is 81.5%. Hypothetical 260 kN threshold, missed-event ratio 5 and attempt cost 0.1 produce a DP72 loss of 0.015483 per scored hour versus 0.027700 for daily measurement, despite worse point RMSE. These are retrospective decision-model outcomes, not validated equipment alarms. Source: historical reports and `results/v030`, `v042`, `v052`.

### 4.2 Feasibility and chronological dispatch

Operating-point-centered adaptive AC restriction approaches the best feasible local nonlinear static reference in load-only tests; it is not globally optimal. On the v0.6.9 annual four-year shared-weather study, ranked rather than head-priority allocation reduces mean static EENS from 10,754.21 to 3,624.11 MWh while LOLE remains 2,508 h. Thermal-only gain under ranked allocation is only 5.77 MWh/year; adding renewables and P–Q storage lowers mean EENS to 2,320.96 MWh. The effect of storage P–Q relative to P-only is policy-specific. Signed seed recovery in A raises accepted stress points from 77 to 110/126 and recovers 1,282 scored rejected allocation trials. Sixteen stress cases remain unresolved. Mean annual EENS rises from 2,320.96 to 2,350.02 MWh/year despite improved renewable use; LOLE falls from 149 to 146.75 h. In six 24 h episodes, recovered ranked dispatch averages 75.09 MWh ENS while the three-hour MPC averages 72.61 MWh, with LOLE 5.83 vs 10 h and differing terminal energy. This is a policy comparison, not proof of algorithm equivalence or globally optimal dispatch. Indicative concurrent runtimes differ greatly but are not controlled performance benchmarks.

![Four matched annual trajectories, original and recovered dispatch.](figures/01_dispatch.png)

### 4.3 Chronological severe-outage estimation

Exact probability of at least 24 cumulative simultaneous-outage hours is 0.05315247 and expected count 4.646338 h/year under the specified synthetic model. Independent forward/backward probability discrepancy is approximately $5.6\times10^{-15}$. At 2,000 paths per estimator, standard error of severe-year duration contribution falls from 0.19914 to 0.01776 h. In contrast, the eight-per-stratum full-network pilot has EENS SE 302.77 MWh versus 273.62 MWh for 16 ordinary years: variance reduction for total energy risk is not demonstrated. At 32 paired constant/shared-weather years the EENS difference is +174.57 MWh/year with approximate 95% paired interval [−216.42, 565.56]; the effect remains inconclusive. The 128-year target remains unfulfilled.

![Paired weather-related EENS differences and sample-size sensitivity.](figures/02_convergence.png)

### 4.4 RTS-GMLC and independent PRAS screening

The investigator's Windows execution of the unchanged Phase C archive reports 220 regression tests and the pinned RTS-GMLC source hashes passing. An exact rounded copperplate reference is 0.233866, 321.051145 and 9,376.125302 MWh EUE at the original, +15% and +25% demands. At 256 Python and 1,024 PRAS replicates per configuration, +15% copperplate LOLE differs by 3.059 combined SE; two zero-variance network comparisons are unresolved. The seeded extension to 4,096 in both tools reports 12/12 comparisons within the three-SE screen, max absolute z=2.419, and all 12 individual tool-versus-exact checks within threshold. The +15% LOLE changes from 1.265625 vs 1.819336 h to 1.790283 vs 1.817871 h (exact 1.777867 h). This supports sampling variability as an explanation, not proof of model equivalence. Original-demand EUE remains poorly resolved. The PRAS simulation comprises 24,576 configuration-years, not independent weather years. The uploaded raw Python annual records, PRAS aggregate outputs and Julia environment were subsequently audited. Both screens reproduce from those records. The public evidence excludes hourly source-derived inputs and personal-path logs; the private original ZIP is retained. The source-file bytes were checked in the investigator’s run, not independently re-acquired during the publication audit.

![Initial and expanded PRAS screening, including unresolved initial comparisons.](figures/03_pras_screen.png){width=90%}

### 4.5 Exact capacity credit and distribution sensitivity

At +15% and +25% RTS demand, the unrounded EUE-based analytical EFC/ELCC pairs for a perfectly firm 400 MW resource are 400/400 MW in both cases; for 400 MW with independent 10% stationary FOR they are 289.406/299.701 and 319.012/331.180 MW. For a hypothetical 400 MW scaled wind profile with annual capacity factor 32.45%, they are 20.756/20.802 and 24.440/24.547 MW. This illustrates correlation of resource output with scarcity, not a general wind capacity-credit value. Independent full-profile Python reproduction and PRAS risk-at-candidate replay of D passed on the investigator’s Windows environment. All 12 analytical rows matched the frozen references. The reviewed archive contains 36 labelled risk rows representing 28 unique configurations of 1,024 annual trajectories each; EUE and LOLE in all 28 are within three estimated standard errors of their exact references (maximum absolute z = 1.353). The rounded crossing calculations and candidate risks were independently recalculated from the archived integer exchange. PRAS native capacity-credit root solver is not exercised by this adapter.

![Exact EUE-based capacity values of three hypothetical 400 MW additions.](figures/04_capacity.png)

For CIGRE, a 1 MW/3 MWh battery per location reduces mean EENS from 2,875.24 to 2,320.96 MWh in four shared-weather years. Doubling energy to 6 MWh changes mean EENS only to 2,320.60 MWh; doubling power and inverter rating at unchanged energy increases EENS to 2,587.11 MWh. The larger resource can implement the smaller-rating policy, so this is not a physical penalty of increased power; the greedy policy fails to exploit the expanded feasible set. Refined locational EENS crossings at buses 1, 10 and 12 are 3.100 (3–4 MW bracket), 0.976 (0.95–1 MW), and 4.499 MW (4–6 MW). The four-year bootstrap quantiles are exploratory and do not account for model or interpolation uncertainty. LOLE is bracketed only at bus 10. Original firm-injection curves remain nonmonotone or unbracketed. The separate ideal local backup comparator reaches the shared-weather storage EENS target at bus 1 at 5.804 MW if island-capable, but not at buses 10 or 12 within tested limits. Do not label this conventional EFC.

![Locational EENS risk curves and tested load increments.](figures/05_locational.png)

## 5. Verification, interpretation and limitations

The verification hierarchy distinguishes regression tests, independent numerical implementations, external numerical tools, statistical screening and physical validation. Historical native pandapower comparisons for v0.6.6–v0.6.9 are already in the public repository (6,155 points). The investigator reports a cumulative 8,556 successful external electrical comparisons including earlier releases and phases A/B/D. The new A/B/D raw records (1,591 points) were audited for hashes, coverage, flags and errors, in addition to the 6,155 previously published v066–v069 points. Earlier 810 points remain reported-only in this release. D adds 305 successful external pandapower checks and one full 9,480 h independent internal chronological replay. Phase D's 76 new policy-years/665,760 scored hours have zero recorded model constraint violations; that is not a guarantee of feasibility in untested physical systems. Model-specific maximum hot spot 109.999988 °C reflects the imposed numerical constraints, not verified transformer thermal rating. No operational control policy should be selected from these results alone.

The largest open research issues are (1) prospective independent asset data and channel conventions, (2) objective-aware annual dispatch and full-year MPC sensitivity, (3) larger CIGRE reliability ensembles and confidence intervals, (4) independent capacity-root comparisons and storage-aware RTS benchmarks, (5) grid-dependent firm-injection comparator repair, and (6) unbalanced network, protection, switching and realistic islanding constraints. Independent solver agreement does not imply physical accuracy. Phase E changes documentation, evidence checks and CI, not the frozen numerical engines. See the accompanying claim register for exact evidence locations and permitted interpretations.

## 6. Conclusions

The consolidated workflow provides reproducible examples of how numerical feasibility, chronological risk and capacity valuation can diverge. Exact and external reduced-system references improve confidence in implementation, while negative results constrain the scope of scientific claims: better feasible-point recovery does not guarantee better EENS, conditional rare-event sampling does not guarantee lower total-risk variance, and larger resource ratings do not guarantee improvement under a heuristic. Location-dependent risk, metric choice and dispatch selection must be reported with capacity values. Further physical and statistical qualification is required before operational or accreditation use.

## Data availability, reproducibility and acknowledgements

Historical raw files and source attributions are listed in `research/provenance_and_rights.md` and the final `THIRD_PARTY_NOTICES.md`. Original software is MIT; this manuscript is not separately licensed by that grant. Source code and frozen outputs are preserved under manifest hashes. RTS-GMLC source files are acquired by pinned commit/blob identifiers rather than bundled; credit DOE/NREL/ALLIANCE for data and SINTEF Energi AS/DynaLoad for measured data. Use the existing isolated Python and Julia environments, preserve original evidence and execute the replay described in `research/reproduction_v070e.md`. No institutional funding, affiliation or endorsement of this independent prototype is asserted. Authorship and original-software licensing have been approved by the investigator. Further scientific review, third-party rights review and explicit GitHub publication approval remain separate. The Phase E frozen candidate passed 235 Windows regression tests and 608 integrity checks before and after the replay. See the post-replay publication record and evidence inventory in `research/publication_v070/`. The rounded exchange is authoritative: the 12-significant-digit display export cannot reproduce 350 half-MW tie roundings per demand scale; reproduce the integer input from pinned sources rather than re-rounding the display CSV.

## References and implementation sources

1. Madshaven et al., “Experimental Study of Clamping Pressure during Step Loading of Power Transformer with and without Prior Energisation,” *Energies* 17(12), 2898 (2024). https://doi.org/10.3390/en17122898.
2. SINTEF Energi AS, Bærug et al., 2024 transformer measurement/calculated data (2025). https://doi.org/10.5281/zenodo.17223516.
3. Bærug, Madshaven, Espedal and Jaufer, “Thermomechanical Modeling of Clamping Forces in Power Transformers With Field Data Validation.” https://doi.org/10.1109/TPWRD.2026.3706135. DynaSpring v2.0: https://doi.org/10.5281/zenodo.17175027.
4. Gao et al., “Methodology to assess distribution transformer thermal capacity for uptake of low carbon technologies,” https://doi.org/10.1049/iet-gtd.2016.0722. Thermal equations used as a model reference, not a compliance determination.
5. pandapower 3.3.0, native CIGRE MV source: https://github.com/e2nIEE/pandapower/blob/v3.3.0/pandapower/networks/cigre_networks.py.
6. Barrows et al., “The IEEE Reliability Test System: A Proposed 2019 Update,” *IEEE Transactions on Power Systems* 35(1), 2020. Dataset: https://github.com/GridMod/RTS-GMLC/tree/3ece0d3725c844056132393ee252b3083dd4eab4.
7. G. Stephen, *Probabilistic Resource Adequacy Suite (PRAS) v0.6 Model Documentation*, NREL/TP-5C00-79698, 2021. https://doi.org/10.2172/1785462. Execution uses v0.9.0, https://github.com/NatLabRockies/PRAS.
8. Smallwood and Sondik, “The Optimal Control of Partially Observable Markov Processes Over a Finite Horizon,” *Operations Research* 21(5), 1973. https://doi.org/10.1287/opre.21.5.1071.

The prior component reports contain additional references, full parameterisations and experimental protocols. Bibliographic metadata and novelty claims require final investigator review before submission.
