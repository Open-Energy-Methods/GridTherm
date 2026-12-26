# Thermal scoring for 0.9.3 development

No independent data have been accepted. Apply the [intake protocol](measurement_intake_v091.md) before opening outcomes. The scoring function cannot verify sensor provenance, calibration, independence or usage rights. A direct winding probe measures its location only.

Use [score](../tools/thermal_scores.py) separately for each channel and contiguous fixed-cadence episode. Pass elapsed integer seconds, measured temperatures, predictions and lower and upper bounds in Celsius. Align all streams to the same timestamps upstream. Split at gaps and changes of cooling or load regime. Keep a log of excluded periods and avoid joining disjoint rows. Use the same timestamps for the frozen model, persistence and thermal baseline. Compare intervals at a common prespecified nominal level.

Bias and error at the first observed maximum use prediction minus observation. Worst underprediction is the largest positive shortfall anywhere in the episode. Positive peak lag means the predicted maximum occurred later. Coverage includes both bounds. Report mean interval width with coverage. Freeze acceptance limits before evaluating an untouched asset.

Run `python -m unittest discover -s tests -p test_thermal_scores.py` for synthetic arithmetic and rejection checks.
