# GT-01 / GT-02 pilot protocol

## Scope
This is an independent two-state reduced-order benchmark, not a reconstruction of Bærug's thermomechanical model, an IEC implementation, or an operational rating recommendation. Results are exploratory. Data supplied by the user have been preserved byte-for-byte; the annual sensor and calculated files are not used in fitting the pilot.

## Provenance
- Bærug, H., Madshaven, I., & Espedal, C. (2025). Supporting data for thermomechanical modelling of clamping force in power transformer in operation (v1.0). Zenodo. https://doi.org/10.5281/zenodo.17223516. Copyright 2025 SINTEF Energi AS; CC BY 4.0. Original README preserved. Cite associated publication once bibliographic record and methodology have been verified.
- Madshaven et al. (2024). Experimental Study of Clamping Pressure during Step Loading of Power Transformer with and without Prior Energisation. Energies 17, 2898. https://doi.org/10.3390/en17122898. Supplement: https://www.mdpi.com/article/10.3390/en17122898/s1. Source article CC BY 4.0; supplied supplementary archive retained in this local research bundle; verify supplement-specific terms before redistribution. Figure 5 and pp. 6–7 inform event labels. No publisher checksum available for the supplement.
- Gao et al. (2017). https://doi.org/10.1049/iet-gtd.2016.0722. Thermal parameter calibration baseline for future reproduction.
- Rommel et al. (2021). https://doi.org/10.1016/j.ijepes.2020.106340. Electrical loss separation and thermal modelling for future work.
- Koziel et al. (2021). https://doi.org/10.1016/j.apenergy.2020.116057. Information quality and asset decisions for future work.

## Data contract
Raw files immutable. Annual timestamp interpreted as timezone-unspecified local-clock strings; transient timestamp is elapsed time, not an absolute date. Columns mapped by exact source header; all temperatures Celsius, time hours for model integration, force kN, pressure MPa, apparent power MVA. NaN retained; no imputation. Annual current/voltage channel definitions unresolved; no MVA conversion. Matching timestamps do not imply matching physical variables: average winding temperature is not hot-spot temperature. Source reports one instrumented 40 MVA ONAN transformer in each release; identity across periods not established.

2023 input labels: power >1 MVA is used solely to detect six transitions in the supplied experiment; it is not a generic operational classifier. O1 and O4 are approximately 12 and 108 elapsed hours from Figure 5. Their ±2 h shifts are illustrative sensitivity scenarios, not measured uncertainty bounds. O8 caption says load removal, while narrative says unload/de-energise; compare both interpretations. No real-world switching procedure is implemented. No calendar times inferred.

## Equations
Let x = [T_o, T_w], where T_o is the measured top-oil channel and T_w the measured LV hot-spot channel (effective lumped states, not volume-average temperatures). Input u = [T_a, e, (S/40 MVA)^2], where e is assumed energisation state. This squared apparent-load proxy assumes a roughly constant voltage and is not measured electrical loss. Rates a,b,c > 0 in h^-1; g coefficients in K/h per dimensionless input.

Independent model:
- dT_o/dt = a(T_a - T_o) + g0 e + g1 q
- dT_w/dt = c(T_a - T_w) + g3 e + g2 q

Coupled model:
- dT_o/dt = a(T_a - T_o) + b(T_w - T_o) + g0 e + g1 q
- dT_w/dt = c(T_o - T_w) + g2 q

These equations use effective coefficients, not identifiable absolute thermal capacities, resistances or loss powers. The coupled model imposes reciprocal heat exchange through an arbitrary capacity ratio b/c. Its poor parameter conditioning is a warning against physical interpretation.

Exact integration uses block matrix exponential of [A B; 0 0] times step length for constant inputs. Numerical equivalence checked against solve_ivp and direct discrete recurrence. Samples at 5-min intervals; zero-order-hold inputs, no look-ahead. Fitting uses bounded positive log parameters (1e-4 to 200), equally weighted temperature residuals, nonlinear least squares; no probabilistic noise model yet.

## Evaluation protocol
Chronological split selected to leave the last loading cycle out of fitting: elapsed day 8 (192 h). Train on days 0–8 excluding split; initialise test once using measured top-oil and LV hot-spot values at day 8; exclude those two initial values from scoring. Replay actual future measured ambient and power, so results are conditional simulations, not operational forecast scores. Test set 864 5-min points per target. Compare constant-initial baseline, independent RC, coupled RC. No tuning on held-out metrics in this pilot. Sensitivity runs refit with both O1/O4 shifted together ±2 h and replay with alternate O8 status. These are exploratory checks, not full uncertainty quantification. Future evaluation needs separate locked validation periods, independent event labels, uncertainty coverage, residual autocorrelation and blocked resampling.

## Research gates
- GT-01A/B: raw checksums, strict schemas and audit complete.
- GT-01C: experimental labels partial (approximate/ambiguous status).
- GT-02/03: independent first-principles pilot and numerical unit checks complete; publication-specific reproduction and independent Alliander comparison pending.
- GT-04: preliminary calibration complete, physical identifiability not established.
- GT-05+: annual data calibration, clamping model, inference, decision analysis and ratings pending.
