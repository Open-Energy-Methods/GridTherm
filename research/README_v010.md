# GridTherm v0.1.0 — transient thermal research foundation

An independent Open Energy Methods research prototype for thermal state estimation in oil-immersed transformers, developed as preparation for READY. It is not affiliated with READY, KTH, SINTEF or the dataset authors.

## Reproduce
Python 3.10+; reference run Python 3.13.5, numpy 2.3.5, scipy 1.17.0, pandas 2.2.3. From repository root:

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python -m gridtherm.run --data data/raw --out results
```

The input audit verifies all three publisher MD5 values and records SHA-256 for each file. Outputs: `audit.json`, `event_labels.csv`, `pilot_model.json`, `pilot_metrics.csv`, `pilot_predictions.csv`, `pilot.png`. See `research/protocol.md` for equations, citations, assumptions and evaluation design; `research/pilot_report.md` for findings. Raw research data are not original GridTherm work; retain their attribution and check individual distribution terms.

## Scope and limitations
Two effective two-state temperature models were fitted to 2023 transient observations. The annual 2024 sensor/model files were audited but not used to fit either model. Test is conditional replay on the final 72 hours with observed inputs and one measured initial condition. No actual thermal rating, lifetime, failure probability, mechanical strength, standards compliance or deployment claims. Coupled fit has a parameter at its lower bound and a poorly conditioned Jacobian. The energisation input has unresolved labels. Model-generated winding averages are not treated as measured hot spots.

## Results (held-out conditional replay)
| Model | Top-oil RMSE (K) | LV hot-spot RMSE (K) |
|---|---:|---:|
| Constant initial temperature | 8.561 | 10.042 |
| Independent RC | 2.673 | 2.969 |
| Coupled RC | 2.913 | 1.917 |

15 tests pass in the reference environment. The coupled model improves winding RMSE but worsens oil RMSE, and fitted physical coefficients are not well identified. This is a useful negative finding, not grounds for claiming one model is superior overall.
