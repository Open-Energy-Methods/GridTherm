# Independent transformer thermal evidence screening

Screened 26 December 2026. No new raw measurements were imported or used for fitting. No new field-validation claim is supported.

| Source | Available evidence | Decision |
|---|---|---|
| [Bærug et al.](https://zenodo.org/records/17223516) and [Madshaven et al. supplement](https://doi.org/10.3390/en17122898) | Already referenced by src/gridtherm/data.py and the third-party inventory | Retrospective checks only. Verify asset and time overlap before accepting any related release. |
| [ETT-small](https://github.com/zhouhaoyi/ETDataset) | Timestamps, six load features and oil temperature. No ambient, cooling stage or measured winding channel in the published eight-column schema. | Potential forecasting benchmark. Insufficient for the physical hot-spot claim. |
| [110 kV field study](https://doi.org/10.3390/app14156841) | Ambient, load, top oil and average winding temperature. Article directs inquiries to the corresponding author. | Request a time series and measurement method if pursued. Average winding temperature cannot establish a local hot spot. |
| [Hydro-Québec study](https://doi.org/10.3390/en19174224) | Top oil, ambient, cooling stage, tap and normalized load. Data availability statement reports privacy restrictions. | Technically suitable for a separate top-oil study only if access is granted. |

## Intake before looking at holdout outcomes

1. Obtain permission for the intended analysis and separately for redistribution. Record file digests, asset lineage, time zone, gaps, resampling, rated load, cooling and tap state. Compare identity and acquisition period against both legacy sources.
2. Require measured ambient, current or documented normalized load, and independently measured oil temperature with location and calibration. For winding hot spots require direct winding probes with location, sampling interval and uncertainty. Record inferred winding outputs separately.
3. Reserve a complete untouched asset or experiment before fitting. Freeze model parameters, initialization, time alignment, gap handling, baselines, tolerances and exclusions. Derive error limits from the measurement uncertainty and intended use before unblinding.
4. Report uncertainty, bias, absolute error, peak underprediction, timing and interval coverage by regime. Preserve failures and unsupported operating conditions. If only oil data qualify, restrict the conclusion to oil.
