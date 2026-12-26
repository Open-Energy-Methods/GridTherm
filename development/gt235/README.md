# Fixed transient baseline against archived measurements

Run `python development/gt235/benchmark.py` from the repository root. [Results](results.csv) are derived from Madshaven et al., Energies 17 (2024), 2898, [supplement](https://doi.org/10.3390/en17122898). See [third-party notices](../../THIRD_PARTY_NOTICES.md). This previously examined asset cannot establish independent validation.

The baseline reuses GT-226 nominal rise curves at unit gain and chooses fixed 180 and 8 minute time constants. For K = MVA / 40, oil approaches ambient plus 60 × ((1 + 8.67 K²) / 9.67)^0.8 °C. Both winding offsets approach 18.04 K^1.6 °C. When disconnected both target rises vanish. Each state moves by 1 − exp(−Δt/τ) of its remaining difference using the preceding minute's inputs. Only the first observations initialize states. No fitting or subsequent temperature updates occur. Identical winding dynamics erase the initial LV/HV difference, limiting probe-specific accuracy.

Score elapsed hours 192 through 264 inclusive at native cadence. All 4,321 timestamps per channel have matched observations for both lags. The missing LV reading lies outside the scoring window. Bias is prediction minus observation. Worst underprediction is the largest positive observed minus predicted temperature. Persistence uses actual readings one or 60 minutes earlier. These references have fresher sensor information than the open-loop simulation. The comparison does not establish equal-horizon forecasting skill.

The primary O8-off case follows the existing event labels including approximate O1 and O4. Keeping O8 energized reduces worst oil underprediction from 16.23 to 6.84 °C. Neither assumption beats either persistence reference on MAE for any channel. Retain both cases until switching records are available. Do not select the better case from temperature outcomes.

## Independent evidence

[An additional winding study](https://doi.org/10.3390/s24144734) directs readers to request data from the corresponding author. No data were obtained. Verify direct probe location, calibration, asset independence, switching states, usage rights and the [intake criteria](../../research/measurement_intake_v091.md) before considering it.
