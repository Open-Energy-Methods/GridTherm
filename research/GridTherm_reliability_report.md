# Reliability trade-offs in distribution dispatch and transformer temperature forecasting

Abhijith Sivaprasadan, MIET

GridTherm technical research report · 1 January 2027 · Independent research

## Abstract

A controller can reduce unserved energy while increasing the number of hours with shortages. Similarly, a thermal forecast can achieve low average error while missing the effects of switching. This study examines both problems using two separate experiments and a numerical stress test. In a synthetic medium-voltage network, eight weather and outage realizations were each simulated under two telemetry schedules and three dispatch policies. Relative to ranked dispatch, refined and adaptive model predictive control reduced annual unserved energy by 53.15 and 44.45 MWh, respectively, but added 22.94 and 15.31 shortage hours. Both reduced mean counts above 1 MWh per hour. In a separate replay of measurements from a 40 MVA transformer, a hybrid model corrected physical forecasts using previously observed errors. Its nominal 90% one-hour bands covered 86.1% of low-voltage and 90.8% of high-voltage winding observations overall. Coverage fell to 4.2% and 7.5% in windows spanning two load changes. In a separate stress test, all 80 accepted hourly decisions agreed with a second AC power-flow solver, while complete solver loss produced no action. These results support reporting shortage severity alongside frequency and evaluating forecast uncertainty separately during transitions. They do not establish safe operating limits.

Keywords: distribution reliability, transformer thermal dynamics, model predictive control, forecast calibration, telemetry loss

## 1. Introduction

A dispatch study usually reports how much demand went unserved. An operator may also need to know how often supply fell short and how severe those deficits were. These questions need separate measures. A policy that spreads a smaller energy deficit over more hours can look preferable on one measure and worse on another.

A related problem arises when operators use temperature predictions to judge available thermal headroom. Forecasts issued during gradual changes can dominate average accuracy even if a model fails around a sudden change in load. The relevant test is whether its stated uncertainty covers the observations in those periods.

This report asks whether dispatch rankings persist across shortage thresholds and whether one-hour forecast intervals retain coverage during load changes. The experiments share a concern with operational decisions under uncertainty. The measured forecasts were never supplied to the simulated controller. The results therefore cannot establish a causal link between forecast quality and grid reliability.

---

## 2. Distribution dispatch experiment

### 2.1 Network, policies and pairing

The GridTherm implementation of the CIGRE medium-voltage network includes renewable generation, battery storage, weather-linked outages and transformer temperature constraints [1, 2]. The comparison uses a ranked dispatch reference and two model predictive control (MPC) policies. Both MPC variants plan up to three hours ahead using current and previous-day observations with persistent topology. Refined MPC uses the earlier planning routine. Adaptive MPC relaxes battery modes, repairs conflicts and changes the reserve setting. The comparison estimates the joint policy effect.

Eight synthetic years (odd seeds 45907 to 45921) each crossed two telemetry schedules with all three policies. Plant parameters, weather, outages, sensor bias and noise were matched within a year. The two schedules varied delays and missingness, including a common 48-hour blackout. Each of 48 paths used 720 warm-up hours and 8,760 scored hours. Electrical and thermal replay checks covered 455,040 simulated policy-hours. No simulated thermal margin excursion was recorded.

### 2.2 Endpoints and statistical analysis

Let e(t) denote energy not served in hour t, in MWh. Annual ENS is the sum of e(t). H(q) counts hours with e(t) strictly greater than q. The primary numerical threshold was 0.000001 MWh. Each policy difference subtracts ranked dispatch under the same schedule. Within each seed, the two differences receive equal weight. The reported estimates average the eight seed means. Marginal 95% percentile intervals resample complete seeds 20,000 times with random seed 234 [2].

### 2.3 Results

Table 1. Mean annual changes from ranked dispatch. Brackets give descriptive bootstrap intervals.

| Outcome | Refined MPC | Adaptive MPC |
|---|---:|---:|
| ENS (MWh) | −53.15 [−62.84, −42.79] | −44.45 [−54.18, −34.69] |
| H(0.000001) | +22.94 [19.63, 25.88] | +15.31 [12.69, 18.44] |
| H(0.01) | +22.13 [18.88, 25.00] | +14.38 [11.69, 18.44] |
| H(0.1) | +19.06 [15.69, 22.19] | +8.56 [6.25, 11.19] |
| H(1) | −2.38 [−4.63, −0.25] | −3.50 [−5.75, −1.75] |

Ranked dispatch averaged 1,569.59 MWh of ENS and 103.75 primary shortage hours. Both MPC policies reduced ENS and increased primary shortage hours in every schedule-averaged year. The sign of the mean hour difference reversed between 0.1 and 1 MWh. Refined MPC still added two hours above 1 MWh in seed 45917. These counts do not measure individual customer interruptions.

---

## 3. Transformer forecasting experiment

### 3.1 Measurements and chronological split

The second experiment used the one-minute supplement of Madshaven et al. [3], recorded on a 40 MVA transformer in Norway. The series spans 264 hours, including both endpoints. Low-voltage (LV) and high-voltage (HV) refer to the instrumented winding channels. A local probe reading does not identify the maximum temperature anywhere in the winding.

The first 192 hours supplied calibration data. The subsequent 72 hours supplied rolling forecast origins and targets. This episode had already informed model development [4]. The chronological split protects forecast timing but does not confer independent validation. The nominal case assumes disconnection at the ambiguous final switching event O8. An alternative replay retains energisation.

### 3.2 Dynamics and correction

The physical model evolves oil temperature and separate winding-minus-oil offsets. Each state z approaches an equilibrium z* over h minutes according to

z(t + h) = z(t) + [1 − exp(−h / τ)] [z* − z(t)].

Equilibrium combines an offset, an energisation term and a term proportional to squared load relative to 40 MVA. Oil equilibrium also includes ambient temperature. The two winding offsets use separate rising and falling response times fitted to 60-minute changes. Each forecast starts from current measurements and holds current forcing constant. The fitted coefficients describe this episode only.

For each winding and lead, ridge regression estimates the future measured-minus-physical residual [5]. Predictors include the physical temperature change and errors of forecasts issued 1, 15, 60 and 240 minutes earlier for the current minute. Coefficients and feature scaling use only pre-split targets. Persistence repeats the current probe value. The rescaling control fits an intercept and slope to physical change alone.

Table 2. Mean absolute error in °C, all 4,261 one-hour origins, O8 off.

| Probe | Persistence | Physical | Rescaling | Hybrid |
|---|---:|---:|---:|---:|
| LV | 0.975 | 1.045 | 1.137 | 0.584 |
| HV | 0.718 | 0.497 | 0.526 | 0.287 |

Historical residuals improved one-hour forecasts beyond rescaling alone. The hybrid also had the lowest four-hour mean absolute error under both O8 interpretations. At one minute, persistence had the lowest mean absolute error on both channels. All forecasts assume immediate access to the origin measurements.

---

## 4. Prediction intervals and switching risk

### 4.1 Evaluation protocol

For each method and forecast lead, a symmetric band uses the empirical 90th percentile of the latest 720 absolute errors whose target observations have arrived [6]. The radius is the 649th smallest error. Each method starts with an empty history at hour 192. A common 960-minute warm-up accommodates the longest lead. One-hour scoring therefore uses 3,301 origins starting at hour 208, a shorter window than Table 2.

A fallback rule selects persistence when the hybrid is missing, when fewer than 60 consecutive completed errors are available, or when the hybrid fails to beat persistence on their recent mean absolute errors. The rule uses only data available at issue time. Its bands use the actual sequence of selected forecasts.

An origin belongs to the transition group when load crosses 1 MVA after issue and by the target time. This retrospective label never selects a forecast. The two transitions generate 120 overlapping one-hour windows. They represent only two events.

### 4.2 Results

Table 3. One-hour hybrid bands under the nominal O8 assumption. Width is the full interval in °C.

| Probe and group | Origins | MAE (°C) | Coverage | Mean width |
|---|---:|---:|---:|---:|
| LV, all | 3,301 | 0.716 | 86.1% | 3.00 |
| LV, no crossing | 3,181 | 0.457 | 89.2% | 3.05 |
| LV, crossing | 120 | 7.602 | 4.2% | 1.62 |
| HV, all | 3,301 | 0.327 | 90.8% | 1.45 |
| HV, no crossing | 3,181 | 0.236 | 94.0% | 1.47 |
| HV, crossing | 120 | 2.737 | 7.5% | 0.86 |

Only five LV and nine HV transition targets fell inside the bands. The largest upper-bound misses were 15.51 °C and 5.49 °C. Both O8 interpretations produced the same crossing counts. For the four-hour hybrid, aggregate coverage fell to 74.1% for LV and 80.3% for HV in the nominal case.

The fallback selected persistence at 1,331 LV and 981 HV one-hour origins. It increased MAE from 0.716 to 0.868 °C for LV and from 0.327 to 0.431 °C for HV. During crossings it covered only five LV and ten HV targets. Recent forecast performance offered little warning of an impending change.

![Annual differences in shortage hours and empirical coverage by transition group](endpoints_v1.svg)

**Figure 1.** Panel A shows mean annual changes from ranked dispatch and marginal 95% bootstrap intervals over eight paired years. Panel B shows the empirical coverage of hybrid prediction bands for low-voltage (LV) and high-voltage (HV) probes. The crossing group contains 120 overlapping forecasts from two events. The panels represent separate experiments.

---

## 5. Short-duration stress tests and electrical verification

### 5.1 Protocol

A separate experiment tested whether the adaptive controller could return electrically feasible decisions under adverse conditions and reject a complete solver failure [7]. Eleven cases used the same eight-hour hot-weather segment, seed 240 and initially empty storage. Perturbations included delayed or missing observations, an additional 10 °C of ambient heating, biased forecasts, high initial demand, renewable export and simultaneous loss of a transformer and a line for four hours. The combined case applied the two outages, heat, missing telemetry and forecast bias together. Two fault injections respectively removed multi-hour plans and all plans.

Each accepted step was checked for energy balance, storage consistency and simulated thermal limits. A second implementation, pandapower 3.3.0, solved the native CIGRE network with the same net active and reactive powers at all 14 demand buses. Acceptance required voltage phasor and terminal current magnitude errors below 0.000001 per unit and slack active and reactive power errors below 0.00001 MW and MVAr, respectively. This comparison conditions on the selected injections. It cannot verify the optimality of the dispatch.

### 5.2 Results

Ten cases produced 80 hourly decisions. All 80 passed the independent power-flow comparison, including eight reverse-flow hours and eight hours with simultaneous outages. Minimum connected voltage was 0.95914 per unit. Maximum voltage and current discrepancies were below 4 × 10⁻¹¹ per unit. When multi-hour plans failed, the controller shortened seven horizons. When all plans failed it returned no action. The rejected run has no estimate of ENS.

![Eight-hour energy not served in ten completed adaptive dispatch cases](stress_v1.svg)

**Figure 2.** Energy not served by perturbation. Orange bars identify the two cases with simultaneous network outages. Empty peak denotes a doubled first-hour load with initially empty batteries. Shorten denotes loss of multi-hour plans. Export completed with zero ENS.

Relative to the 4.59 MWh reference, the simultaneous outages raised ENS to 75.57 MWh. Adding heat, missing telemetry and forecast bias raised it by another 11.26 MWh. These deliberately selected cases quantify sensitivity over one segment. They cannot establish event frequencies or separate the interactions among the combined perturbations.

---

## 6. Discussion and conclusions

The annual results expose a choice between total energy curtailed and the frequency of shortfalls. A decision based on ENS alone favours refined MPC on average. A decision based on hours above 1 MWh favours adaptive MPC. A decision based on all hours above the primary threshold favours ranked dispatch. The choice of threshold should precede policy selection and reflect the consequences of the shortage.

For transformer monitoring, the intervals were narrower during load crossings even though errors were larger. The rolling estimator draws on past residuals. When the preceding hours are quiet, those residuals contain little information about a future step. The observed failure therefore warrants testing forecasts conditioned on switching schedules actually available to the operator. Using the realised transition time as a predictor would invalidate that test.

### 6.1 Limits and next experiment

Eight synthetic years provide a small sample of possible grid conditions. The bootstrap intervals describe variability among these years. They omit structural model error. A proposed 30-year confirmation design remains unexecuted [2]. The thermal experiment covers one previously studied asset. Adjacent forecasts overlap, and only two load transitions enter the interval evaluation. These data cannot support a general probability of coverage during switching.

A prospective study should reserve an untouched transformer or experiment, verify sensor location and calibration, and record switching notice times. Compare scheduled and unscheduled events separately, with upper-bound misses, width and fallback frequency reported alongside average error. Only after these tests should a closed-loop simulation investigate how forecast uncertainty affects dispatch. The present results support a research comparison, without operational rating or protection approval.

### 6.2 Data, software and disclosure

The public repository contains the simulation summaries, scoring code, tests and source notices. The software licence does not extend to third-party measurements. This independent technical report has not undergone peer review. AI tools assisted implementation, analysis and drafting.

### References and reproducibility

[1] [Open Energy Methods. GridTherm v0.9.2. Software release and verification records.](https://github.com/Open-Energy-Methods/GridTherm/releases/tag/v0.9.2)

[2] [GridTherm GT-234. Paired dispatch campaign, seed-level differences and confirmation design.](../development/gt234/README.md)

[3] [Madshaven, I. et al. (2024). Experimental Study of Clamping Pressure during Step Loading of Power Transformer with and without Prior Energisation. Energies 17, 2898. doi:10.3390/en17122898.](https://doi.org/10.3390/en17122898)

[4] [GridTherm GT-236 and GT-237. Chronological calibration and winding residual diagnostics.](../development/gt237/README.md)

[5] [GridTherm GT-238. Rolling-origin forecasts, correction methods and matched scores.](../development/gt238/README.md)

[6] [GridTherm GT-239. Empirical prediction intervals, transition partitions and fallback audit.](../development/gt239/README.md)

[7] [GridTherm GT-240. Fault-injection protocol, accepted points and pandapower comparison ledger.](../development/gt240/README.md)
