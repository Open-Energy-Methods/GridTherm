# Local thermal comparison

Apply the [measurement screen](measurement_intake_v091.md) before viewing observations. No additional field data were accepted. The [Najafi et al. dry-type transformer dataset](https://data.mendeley.com/datasets/8mg8mkc7k5/2) contains infrared imagery, which cannot supply the required oil or direct winding channel. No images were downloaded.

After independent review, run `python tools/thermal_episode.py episode.csv metadata.json` locally. Keep restricted inputs and output private. Prepare the following CSV header in this exact order.

```csv
elapsed_s,ambient_c,load_pu,cooling,tap,observed_c,model_c,lower_c,upper_c,baseline_c
```

Use one regular episode within one prespecified load band, cooling state and tap position. Record integer elapsed seconds, Celsius temperatures and nonnegative per-unit load. Split at gaps. Align predictions upstream using only information available at forecast time. Supply a frozen physical baseline and model predictions with bounds at a documented nominal level. Include finite values on the initialization row, which contributes only the first persistence observation. See the [synthetic example](../tests/test_thermal_episode.py).

The JSON object requires the exact input file digest in sha256 (lowercase hex), positive integer step_s and channel (top_oil or direct_winding_probe). Provide nonempty strings for asset, source, calibration, location, protocol and rights. Reference the frozen protocol covering baseline parameters, uncertainty and exclusion limits. Set analysis_allowed, lineage_reviewed, untouched and protocol_frozen to JSON true only after documented review. These declarations cannot establish independence or permissions automatically. Analysis permission does not imply redistribution rights.

All methods use the same scored rows. Persistence predicts the previous observation. Negative MAE differences favor the model. [Peak and coverage definitions](thermal_scores.md) apply only to model predictions. The tool checks alignment and arithmetic, not causality or calibration. Do not infer winding maxima from oil or individual probe locations.
