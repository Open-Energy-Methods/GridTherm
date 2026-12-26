# GT-238 rolling winding forecasts with residual correction

Run `python development/gt238/hybrid.py` from the checkout root to regenerate [scores](scores.csv). Run `python -m unittest discover -s tests -p test_gt238.py` to check chronology, output reproduction and agreement with [GT-237](../gt237/README.md). These are retrospective results on the previously examined Madshaven et al. [supplement](https://doi.org/10.3390/en17122898). See [third-party notices](../../THIRD_PARTY_NOTICES.md).

## Forecast definition

Use the first 192 hours for calibration. At each minute from hour 192, predict the observed LV and HV probe temperatures 1, 60 and 240 minutes ahead through hour 264. Assume current sensor readings arrive without delay. Use nominal O1 and O4 timing and repeat both O8 interpretations. The final switch state is an assumption, not an observed input.

- Persistence repeats the origin probe reading.
- Physical uses the directional GT-237 response with oil and winding initialized from the current readings. Hold forcing constant at origin values.
- Rescale adds a fitted intercept and a multiple of predicted change from the current probe reading. The multiple is unconstrained.
- Hybrid adds four more predictors. At origin t, each is the measured temperature at t minus the physical forecast for t issued 1, 15, 60 or 240 minutes earlier. No forecast uses a later measurement.

Fit separate linear residual models for each horizon and winding. The target is measured minus physical temperature at the forecast endpoint. Use only endpoints strictly before the split, identical complete training rows for both corrections, training-only standardization, an unpenalized intercept and ridge penalty 0.01 times the coefficient squared norm added to mean squared error. The physical parameters and corrections share calibration data. Freeze all coefficients during evaluation. If error history is incomplete, use the uncorrected forecast. Missing evaluation observations halt this replay.

## Nominal O8-off mean absolute errors in °C

| Probe | Minutes | Origins | Persistence | Physical | Rescale | Hybrid |
|---|---:|---:|---:|---:|---:|---:|
| LV | 1 | 4320 | 0.019 | 0.025 | 0.032 | 0.024 |
| LV | 60 | 4261 | 0.975 | 1.045 | 1.137 | 0.584 |
| LV | 240 | 4081 | 3.416 | 3.659 | 3.190 | 2.966 |
| HV | 1 | 4320 | 0.013 | 0.020 | 0.023 | 0.021 |
| HV | 60 | 4261 | 0.718 | 0.497 | 0.526 | 0.287 |
| HV | 240 | 4081 | 2.648 | 2.013 | 1.987 | 1.703 |

The hybrid has the lowest aggregate MAE at both longer leads under either O8 assumption. Persistence wins at one minute. Overlapping origins share one episode. This is exploratory model development, with no independent validation or operational recommendation.

## Where the result fails

The crossing group contains a change across the 1 MVA threshold after origin through target. This label is for scoring only. In the 120 one-hour windows spanning the two load transitions, nominal hybrid LV and HV MAE were 7.60 and 2.74 °C versus 7.38 and 2.38 °C for persistence. Outside those windows hybrid errors were 0.38 and 0.22 °C. Worst nominal one-hour LV underprediction was 15.85 °C. Bias uses predicted minus measured temperature. Worst underprediction is the largest positive shortfall. No future transition label may select a predictor at runtime.
