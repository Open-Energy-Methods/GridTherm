# GT-237 winding error diagnosis

Run `python development/gt237/diagnose.py` to reproduce [residuals](residuals.csv) from [GT-236](../gt236/README.md). Same previously examined Madshaven et al. [supplement](https://doi.org/10.3390/en17122898), nominal O1/O4 timing, both O8 interpretations. See [third-party notices](../../THIRD_PARTY_NOTICES.md). This exploratory analysis follows inspection of GT-236 errors. It cannot confirm performance on new assets.

## Where the error occurs

At 60 minutes with O8 off, LV bias is −11.91 °C across load starts and +7.80 °C across stops. These are 60 overlapping windows for each of just two transitions. Together they account for about 9% of summed absolute LV error. Away from crossings, idle and loaded MAE remain 2.75 and 2.81 °C. Oil MAE is 0.40 °C overall versus 3.17 °C for the LV-minus-oil offset. Component errors add with sign, so their absolute means need not sum.

The load partition marks crossings of 1 MVA after origin through target, otherwise grouping by origin load. Idle can include energized no-load periods. The separate trend partition uses observed probe change over the horizon, including exact ties. These retrospective labels never select a forecast. Bias is predicted minus measured. All temperature errors are in °C.

Replaying observed intervening ambient, load and assumed switching minute by minute reduces LV MAE to 4.41 °C at starts and 0.62 °C at stops, but only to 2.77 °C overall. This diagnostic uses future inputs and is excluded from forecast comparisons.

## Does direction help?

Keep GT-236 oil and equilibrium coefficients fixed. Within the first 192 hours only, regress the measured 60-minute offset change on equilibrium minus initial offset through the origin. Fit once pooled and separately by sign of that initial gap. Map slope to 1 − exp(−60/τ) with τ bounded to 1–1440 minutes. Apply these effective response times at all leads, holding origin forcing fixed. Direction refers to offset relaxation, not the observed future probe trend. The fitted times include input variability and cannot identify material properties.

| One-hour MAE, O8 off | GT-236 | Pooled | Directional | Persistence |
|---|---:|---:|---:|---:|
| LV | 2.972 | 1.116 | 1.045 | 0.975 |
| HV | 0.791 | 0.546 | 0.497 | 0.718 |

Most improvement comes from matching the calibration objective to the forecast horizon. Directional HV also beats persistence at four hours under both O8 assumptions. LV remains worse at all three leads and both O8 settings. Neither channel beats persistence at one minute. Retain the current baseline and test the alternatives on untouched episodes before adopting them.
