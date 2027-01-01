# Robustness and external power flow

Run from the checkout root with `python development/gt240/stress.py` and then `python development/gt240/external.py` in an environment with the benchmark extra. Use standard Python with assertions enabled. Both overwrite local study outputs. Use a disposable checkout. Solver versions can change selected actions. The archived [points](points.json) alone suffice for the second command.

## Protocol

Seed 240, hours 11–18 of the hot profile, empty initial storage, sampled plant, immediate observations unless perturbed. The reference and each perturbation start independently. Delay grows to three hours. Blackout removes both streams on steps 1–6. Heat adds 10 °C. Forecast bias reduces future demand by 20% and raises future renewable availability by 30% while preserving the current step. The outage disconnects transformer 1 and line index 1 together on steps 2–5 with tie S1 closed. Combined applies heat, blackout, bias and both outages. The empty-storage case doubles first-hour load. The export case scales demand to 35%, quadruples renewable availability and adds 22 MW available at bus 1 to force reverse substation flow.

Fault injection rejects every multi-hour plan in one case and all plans in another. The first yielded seven shortened horizons and the normal final one-hour solve. The second returned no action. The rejected case remains in [the ledger](stress.json). Failures are not evidence of physical infeasibility.

## Results and limits

Ten cases produced 80 accepted hourly decisions, with storage closure and independent electrical feasibility checks. Unserved energy rose from 4.59 MWh in the reference to 75.57 MWh for the double outage and 86.83 MWh in the combined case. Nonzero shedding can be required for feasibility. These deterministic cases do not estimate event probabilities.

The native pandapower 3.3.0 CIGRE network used the archived net P and Q at all 14 buses. All 80 [comparisons](comparison.csv) passed including eight reverse substation hours, eight outage hours and a minimum connected voltage of 0.95914 pu. Maximum voltage phasor and terminal current magnitude errors were below 4e-11 pu. Slack P and Q errors were below 2e-9 MW and MVAr respectively. Acceptance thresholds were 1e-6 pu and 1e-5 MW or MVAr. This checks AC solutions for supplied decisions, not the controller objective or field performance.

External replay input SHA-256: `7ae97bb26fdea83fb1091a0bd63688dec74c82132012b32506269cc935e587e6`. The external run used Python 3.12.16 on Linux. CI checks the archived comparison inventory and solves the saved points locally. It does not reinstall pandapower.
