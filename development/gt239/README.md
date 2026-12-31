# GT-239 empirical interval audit

Read the [scientific report](../../research/GridTherm_reliability_report.md) for methods, results and limits. Run `python development/gt239/intervals.py` from the checkout root to regenerate [scores](scores.csv) from the previously examined Madshaven et al. [supplement](https://doi.org/10.3390/en17122898). See [third-party notices](../../THIRD_PARTY_NOTICES.md).

The nominal 90% radius is the higher empirical quantile of 720 completed errors, separately for every lead, winding, O8 interpretation and method. Scores and fallback comparisons round errors to eight decimal places to stabilize ties. For signed error e = observation minus point prediction and radius r, interval score is 2r + 20 max(|e| − r, 0). Lower is better. Above and below count strict misses. Worst above is the maximum positive exceedance of the upper endpoint. Stable means no crossing of the 1 MVA threshold, not constant load. Only fallback rows count persistence selections.

Neither the empirical bands nor the fallback justify operational use. The historical crossing label cannot warn a controller. Missing evaluation observations abort the replay. The fallback assumes persistence is available and does not address loss of the current probe. Do not silently drop unsupported forecasts.

Run `python -m unittest discover -s tests -p 'test_gt23[89].py'` to verify forecast timing, maturity, quantiles, partition arithmetic and archived scores.
