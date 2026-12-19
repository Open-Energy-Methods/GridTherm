# Operating-point-centred electrothermal AC restrictions — v0.6.6

## Scope and evidence

Independent research prototype. Load-only balanced 15-bus CIGRE MV reconstruction from the v0.6.5 release; 110/20 kV, 25 MVA base, π lines and phase-shifting transformers. No new equipment data or failure-rate calibration. The user's Windows log reports 204/204 native pandapower 3.3.0 comparisons for v0.6.5, maximum complex voltage error 9.6303e-12 pu, terminal current error 3.2352e-11 pu, slack P/Q errors 2.3871e-10 MW/2.0392e-9 MVAr. Raw CSV and JSON have not been independently received/hashed. The new schedules are internally replayed; native pandapower replay is supplied but not executed here. No claim of thermal field validation, global OPF optimality, protection feasibility or operating approval.

## Mathematical formulation

All quantities in per unit unless otherwise indicated. Let `v*` be the complex voltage vector at a solved feasible anchor, `s*` its complex PQ demand, and `s = s* + Δs`. For energized buses the exact reduced AC equation is `v = w - Z conj(s/v)` (elementwise division). Write `e = v/v* - 1`, `B = diag(1/v*) Z diag(1/conj(v*))`, and `K = B diag(conj(s*))`. The exact centered equation is

```
e - K conj(e) = -B conj(Δs) + B h(e) + ε
h(e) = [conj(Δs) conj(e) - conj(s*) conj(e)^2] / [1 + conj(e)]
ε = [w - Z conj(s*/v*) - v*] / v*
```

The small numerical anchor residual ε is explicitly included. The real-linear map `L: e -> e - K conj(e)` has real block form `[[I-Re K, -Im K],[-Im K, I+Re K]]`. At nonsingular anchors, define `L^-1 B h = U h + V conj(h)` by solving the real block system for real and imaginary unit columns. Let `e_lin = -U conj(Δs) - V Δs` and `η = L^-1 ε`. For `||e||∞ <= r < 0.5`,

```
|h| <= [r |Δs| + r² |s*|]/(1-r) = m
|e - e_lin| <= (|U|+|V|) m + |η| = E
```

The induced complex infinity-norm Lipschitz bound for the preconditioned remainder map is the maximum row of

```
(|U|+|V|) [|Δs| + (2r+r²)|s*|] / (1-r)².
```

The LP restricts this bound to ≤0.999 and enforces `|e_lin|+E <= r` via a 32-sided projection polygon. This is a sufficient self-mapping and contraction condition; the unique fixed point in the specified disk is feasible for the modeled equation. This is a floating-point implementation of an analytical sufficient condition, not interval-arithmetic certification. It may exclude feasible points. Outside the disk, no uniqueness claim is made.

For fixed complex demand per bus `d`, load fractions `f` and anchor `f*`, write `Δs = d (f-f*) / S_base`. Auxiliary `t >= |f-f*|` makes `m` affine in LP variables. Lower voltage is bounded by the real component of `1+e`, and upper voltage is bounded by projection planes. For terminal currents `i = i* + H e`, `H = C[:,energized] diag(v*)`, the exact linear correction is `H e_lin` and the error bound uses `|H U| + |H V|`, preserving cancellations before the absolute value. Polygon planes are rotated around the anchor current angle to reduce artificial loss at the center. All 34 terminal currents, including open-stub charging and both transformer terminals, are constrained. Physical current and voltage limits are the same as v0.6.5.

## Algorithms

* Fixed: v0.6.5 radius 0.16, no-load-centered restriction.
* Radius-only: maximize certified served load over radii 0.09, 0.12, 0.16, 0.20, 0.25.
* Adaptive: radius-only seed, up to three recenterings, local radii 0.008, 0.025, 0.065. Accept only strictly improving LP solutions with residual ≤1e-8 and successful nonlinear replay; preserve prior solution if no improving certificate is found. Full connected demand is a trivial upper bound. An empty/disconnected network is not energized.
* Local nonlinear reference: reduced-space SLSQP, exact AC solve per candidate, analytic voltage/current derivatives from the nodal power Jacobian, objective total served active demand. Starts from adaptive solution, plus separate static multistart analysis from fixed and reduced-load anchors. Accept only feasible non-worse candidates after replay. SLSQP status and acceptance are distinct; a feasible iterate is not necessarily a converged optimum. No global optimum is asserted except when all connected demand is served.
* Six-hour block planner: full within-block demand, ambient and topology are known; no knowledge of the next block. Initial state is carried from the previous nonlinear replay. The seed solves a joint LP with no-load AC restrictions and current limits as variables. Transformer heating uses conservative piecewise-linear secants of the convex upper-bound steady-state curves, 15-minute exact state recurrence, and all four endpoint combinations for oil/gradient over each interval. Then up to two centered joint LP refinements use the three local radii. Accept only improving schedules that pass nonlinear electrical and thermal replay. No forecast-driven claim; no terminal SOC, DER or storage in this release.

The initial hot/none/nonlinear run hit a 0.384 microkelvin excess over 110 C. The exact zero-load enclosure at the next hour was already above the threshold, so the hourly thermal-cap function refused to continue. The original traceback is retained. The corrected run uses a 2e-6 pu inward current guard on binding hourly thermal caps, and a 1e-4 K inward thermal guard for the six-hour LP. These tighten, not relax, constraints. All chronological jobs were rerun under these policies. The frozen v0.6.5 baseline remains unchanged.

## Experimental protocol

Static cases: 9 topologies × 8 demand patterns (four uniform factors 0.65, 0.85, 1, 1.15; four deterministic random bus-specific perturbations, seed 6606). Includes blackout. Multistart reference: 216 runs. Centered certificate checks: 8 energized topologies × 24 anchors (seed 6607), four points along each certified segment when its origin is certified. The nonlinear nodal root and independent fixed-point solution algorithms use the same circuit. No uncertainty weights.

Chronological: same v0.6.5 cold/mild/hot demand and ambient curves, 48 h, 4 events per weather (none/T1/T2/line 2–3), contingency hours 28–35, same prescribed inter-feeder restoration. All new controllers use dynamic thermal headroom; static-rating policies are not changed here. Hourly adaptive and nonlinear use current observed inputs only; block6 has six-hour perfect information and thus a different information set. Compare deterministic ENS over the same scenarios. This is not annual EENS. The two thermal heating factors are fixed at +8% oil, +10% winding; time constants and illustrative 95 C oil / 110 C hotspot constraints are inherited synthetic parameters. Actual nonlinear currents propagate state. No direct CIGRE transformer calibration.

## Results

72 static cases: mean served MW fixed 24.900959, radius-only 25.199737, adaptive 26.326619, best local nonlinear 26.327426 (includes blackout and disconnected cases). Radius tuning alone recovers 20.94% of the aggregate fixed-to-local-reference gap; recentering recovers 99.9435%. Maximum individual adaptive/local-reference gap 0.00674845 MW. The meshed stock-load case recovers the full 2.908 MW and attains the full demand upper bound. Static multistart: 213 of 216 formal SLSQP/shortcut success statuses; all returned schedules are feasible, including fallbacks. 768 sampled certified points passed; max complex voltage solver difference 2.53e-11 pu, current difference 6.97e-11 pu, certificate residual 5.86e-10.

| Method | Mean 48h ENS (MWh) | Peak hot enclosure (C) | Peak oil (C) |
|---|---:|---:|---:|
| Fixed v0.6.5 | 143.957649 | 102.473470 | 86.973026 |
| Adaptive hourly | 103.274566 | 109.999555 | 92.309513 |
| Local nonlinear hourly | 103.265283 | 109.999987 | 92.305310 |
| Six-hour block | 102.179335 | 109.997100 | 92.491068 |

Adaptive reduction 28.2605%; block reduction 29.0213% versus fixed. Block improvement versus adaptive only 1.0605%, concentrated in all four hot cases (mean 122.704 to 119.339 MWh); block6 loses slightly in all eight cold/mild cases. The hourly local reference has 561/576 formal success statuses and 576/576 feasible accepted schedules (including full-demand shortcuts); the chronological nonlinear strategy can be worse in individual scenarios because locally optimizing each hour changes future thermal states. The block strategy completes 96 blocks with 177 accepted centered refinements. Runtime seconds in CSV are observed wall time under parallel execution and not isolated performance benchmarks. No global optimum or universal superiority is claimed.

1,728 new hourly schedules independently checked with nonlinear nodal root and fixed-point algorithms. No electrical/thermal violations within numerical tolerances. Independent fixed-point + dense one-minute thermal replay: 1,728/1,728 passed, max complex voltage difference 1.039e-10 pu, current difference 8.566e-11 pu, power balance residual 3.734e-12 MVA. Max dense hotspot 109.999889 C. Quarter-step interval enclosure dominates dense sampled maxima within numerical tolerance (minimum observed margins -5.9e-11 K oil, -1.93e-10 K hotspot). This is a deterministic model cross-check, not an external thermal benchmark.

## Reproduction and follow-up

Run `python -m gridtherm.cigre_opf_study --workers 4`, then `python -m gridtherm.cigre_opf_ablation`, `python -m gridtherm.cigre_opf_verify`, and `python -m gridtherm.cigre_opf_review`. `--resume` reuses checkpoint CSVs only when generated by the same code and settings; do not resume across changes. Timing values vary. Use `python -m gridtherm.cigre_opf_external` in the user's working native pandapower 3.3.0 environment to replay all saved new schedules. No frozen results are changed. This external runner has not been executed in the present environment; compare raw results and checksums before recording external qualification.

The next substantive research extension should add DER and energy-limited flexibility to the CIGRE multi-bus model under signed P/Q and inverter capability constraints, followed by chronological multi-bus reliability and capacity valuation; independent RTS-GMLC/PRAS and experimental transformer validation remain outstanding.
