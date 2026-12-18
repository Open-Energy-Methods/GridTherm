# GridTherm v0.4.0 — Bayesian thermal inference and causal force state estimation

## Scope and preregistration status
Independent research prototype. This is a retrospective development study, not a prospective preregistered or blind external validation. Annual raw sensor records from Bærug et al. (2025), DOI 10.5281/zenodo.17223516 (CC BY 4.0, SINTEF Energi AS); companion paper DOI 10.1109/TPWRD.2026.3706135. Prior versions also use Madshaven et al. (2024), DOI 10.3390/en17122898. No measured force from the calculated file is used in the new estimation methods. Preserve all original data and checksums. The 2024 periods follow v0.3: January–June fit; July–September model selection and interval scaling; October–December reused development evaluation. The original paper's manufacturer parameters and channel conventions remain unresolved.

## Residual dependence and force inference
The fixed v0.3 model uses mean winding mid-spot and a 96 h filtered mean-oil proxy. Let r_t = F_obs,t - F_base,t. The training lag-1 correlation is 0.9889 (3032 pairs); Q4 lag-168 correlation is 0.7200 (1928 pairs). Exact elapsed-hour pairs only; missing values are not compressed. This motivates a stochastic discrepancy state rather than a claim of viscoelastic relaxation.

The latent residual follows d_t = phi*d_(t-1)+w_t, with w_t Gaussian variance q; measurement residual r_t = d_t+v_t, variance R. The OU version uses phi=exp(-1/tau), and the random walk uses phi=1. For a gap of delta hours, transition is phi**delta with variance q*(1-phi**(2*delta))/(1-phi**2), or q*delta for a random walk. The scalar Gaussian filter produces pre-assimilation predictive mean and variance; no present target is used to predict itself. State parameters use training-only marginal likelihood, with two optimisation starts. OU initial variance is stationary, RW initial variance is 100 kN². Validation mean NLL for daily updates selects OU (1.172 vs 1.246). Both fits hit the observation variance lower bound exp(-12) kN²: process/measurement variance separation is unresolved. The posterior state is exact conditional on fitted parameters; it is not full Bayesian mechanical parameter inference. The latent state is a statistical discrepancy, not an identified material or structural property.

Force sensor availability scenarios: all eligible preceding observations before Q4; then hourly, every 24 h, every 168 h or no updates, starting on October 1. A prediction at an eligible update time is scored before its update. All observed Q4 targets are scored; withheld-only OU rows are separately retained. True missing targets cannot be assessed. All methods use contemporaneous measured temperature proxies, hence are conditional estimates and not forecasts with unknown temperatures. Random-walk and last-residual persistence comparators use identical update availability. Fixed baseline intervals use a training residual standard deviation. Nominal 90% Gaussian predictive intervals and interval scores are reported, without assumption of independent evaluation samples.

| Q4 schedule | Updates | Fixed RMSE | Persistence RMSE | OU RMSE | RW RMSE | OU coverage | RW coverage |
|---|---:|---:|---:|---:|---:|---:|---:| 
| Hourly | 2152 | 4.936 | 0.310 | 0.335 | 0.310 | 93.6% | 93.5% |
| Daily | 89 | 4.936 | 1.125 | 1.269 | 1.125 | 89.4% | 92.2% |
| Weekly | 13 | 4.936 | 1.795 | 3.350 | 1.795 | 81.4% | 98.7% |
| None | 0 | 4.936 | 3.195 | 4.885 | 3.195 | 63.8% | 100% |

All RMSE in kN, n=2152 per row. RW intervals have mean widths 1.06, 3.58, 9.51, 32.63 kN respectively. The simpler RW/persistence models outperform the validation-selected OU on point accuracy; the RW is extremely wide without updates. No method is validated as a standalone substitute for clamping-force instrumentation. Choice of cadence is a simulation intervention on observation availability, not a physical sensor investment recommendation. True force sensor failure may not be random.

## Block bootstrap
300 replicates each of 24 and 168 h contiguous complete-case pairs from training, sampling blocks with replacement and refitting the constrained static force mapping at fixed 96 h proxy time constant. Precomputed features are sampled with their targets; no filtering through artificial block boundaries. Eligible start counts 2804 and 1927. The 5th–95th percentiles for winding gain are [3.086,3.368] and [2.947,3.283] kN/K, respectively. These are conditional sensitivity ranges, not formal physical parameter confidence bounds; missingness, seasonality and model selection are not accounted for.

## Bayesian thermal inference
For each of top/bottom oil and HV/LV mid-spot, define rho=exp(-1/tau), with effective offset and load gain beta. The conditional observation equation is

    T[t] = rho*T[t-1] + (1-rho)*(ambient[t-1]+beta0+beta1*(I[t-1]/40)^2) + eps[t].

Here 40 A is a proxy scale, not a nameplate rating. 4222 contiguous training transitions for each channel. Gaussian independent innovations are a modelling assumption; observation noise is not separated from process discrepancy. Discrete log-uniform tau prior on 240 log-spaced points from 0.5 to 168 h; beta | sigma² ~ N([10,5],10000*sigma² I), sigma² ~ inverse-gamma(2,0.1). For each tau, Gaussian likelihood and conjugate normal-inverse-gamma prior give closed-form conditional beta and sigma² posterior. Marginal likelihood weights the tau grid, followed by 800 independent posterior draws per target (seed 20261217). This is Bayesian inference for a simplified model, not MCMC. The grid resolution limits tau credible interval resolution. Priors do not impose positivity on beta; all retained sampled offset/gain values are positive for these data. No claim of physical parameter identification. No cross-sensor joint uncertainty modelling.

Predictive draws simulate with observed current and ambient inputs, propagate hourly innovations, and initialise with measured temperature at gap and split boundaries, excluding those reset observations from scoring. The Q4 median trajectory RMSE is 0.962/0.627/0.809/0.954 K (top/bottom/HV/LV). Unlike v0.3 free-run fitting, the Bayesian likelihood is conditional on previous measured temperature. The nominal 90% raw intervals under-cover all four sensors. A separate empirical validation-only factor rescales each side's interval width using the 90th percentile of the corresponding normalized absolute validation residual; this is not distribution-free conformal coverage for dependent data. No Q4 targets are used for scaling.

| Target | Raw Q4 coverage | Scaled Q4 coverage | Raw width K | Scaled width K |
|---|---:|---:|---:|---:|
| Top oil | 82.6% | 96.9% | 2.34 | 4.50 |
| Bottom oil | 51.8% | 84.0% | 0.93 | 1.65 |
| HV mid-spot | 70.9% | 83.6% | 1.70 | 2.19 |
| LV mid-spot | 76.8% | 81.2% | 2.27 | 2.51 |

Scaling improves interval scores for three sensors but worsens top oil (4.64 to 4.95 K). The coverage failure and schedule-dependent force results are central negative findings: calibrated uncertainty cannot be assumed from a Bayesian model alone. Seasonal and serial discrepancy need explicit treatment. No failure probability, actual lifetime, or operational rating established.

## Reproduction and follow-up
From repository root, with NumPy/Pandas/SciPy/Matplotlib and pytest: `python -m gridtherm.uncertainty`, `python -m gridtherm.plot_uncertainty`, `python -m pytest -q`. v0.3 results are required inputs, retained in the archive; rerun prior versions in README for a full rebuild. 41 tests passed; the added tests cover causal predictions, withheld and missing observations, gap propagation for both state models, scheduling, synthetic posterior recovery, held-out target isolation and interval score. Synthetic recovery is code verification, not real equipment validation. Future work: train/calibrate rolling blocked sensor-gap tests with randomized schedule phases and confidence estimates; evaluate causal discrepancy alternatives and joint thermal uncertainty; acquire independent equipment data and physical parameters before decision value or rating. No direct DynaSpring comparison or full mechanical Bayesian parameter fit completed. AI-assisted implementation and analysis require independent review before submission.
