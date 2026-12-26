# GT-236 calibrated thermal forecasts

This retrospective replay uses the previously examined Madshaven et al. [supplement](https://doi.org/10.3390/en17122898). See [third-party notices](../../THIRD_PARTY_NOTICES.md). Run `python development/gt236/study.py` from the repository root to regenerate [fit diagnostics](fits.csv) and [forecast scores](scores.csv). The source checksum and minute grid are checked before fitting.

## Design

Fit the first 192 hours only. Simulate oil temperature and two separate measured winding-minus-oil differences from their initial values with exact one-minute exponential steps. Each equilibrium is offset + idle × energized + gain × energized × (MVA / 40)², plus ambient for oil. Use bounded least squares on observed residuals, skipping missing measurements without skipping state transitions. Negative offsets describe sensor and location effects. These are effective dynamics, not identified material properties.

At every minute from hour 192, initialize from measured oil and the corresponding winding probe. Freeze ambient, power and switch state at that origin. Recombine predicted oil and the predicted offset for each probe. Compare with the last observed channel value at identical targets through hour 264. Persistence needs only its own channel. No future load or temperature is supplied. Horizons overlap, so rows are dependent. GT-235 used open-loop initialization and different input information. Do not compare its errors directly.

Vary O1 and O4 independently by −2, 0 and +2 hours, refitting each combination. Cross with O8 off or energized, holding calibration fixed. Other transitions follow the observed 1 MVA threshold. These 18 scenarios describe sensitivity, not probabilistic bounds.

## Results

Nominal O1 and O4 with O8 off. Entries give calibrated MAE / persistence MAE in °C.

| Lead | Origins | Oil | LV probe | HV probe |
|---|---:|---:|---:|---:|
| 1 minute | 4320 | 0.038 / 0.030 | 0.093 / 0.019 | 0.024 / 0.013 |
| 60 minutes | 4261 | 0.399 / 0.522 | 2.972 / 0.975 | 0.791 / 0.718 |
| 240 minutes | 4081 | 1.114 / 1.962 | 4.878 / 3.416 | 2.596 / 2.648 |

Oil improves at 60 and 240 minutes in all scenarios. Persistence wins at one minute throughout. LV loses at every horizon, including a nominal worst four-hour underprediction of 22.58 °C. HV changes direction across assumptions at both longer leads. Do not promote this model for operational temperature limits.

All 27 column-normalized residual Jacobians had rank four, condition numbers 4.60–10.89 and no active bounds. This tests local sensitivity only. Across switch schedules the fitted time constants span 642–705 minutes for oil, 39–41 for LV and 156–232 for HV. The HV spread warrants checking switch logs and separating sensor dynamics from thermal response before assigning physical meaning. No independent transformer or new validation data were introduced.
