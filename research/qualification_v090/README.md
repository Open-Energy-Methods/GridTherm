# Annual synthetic qualification (GT-231J)

Scope: four matched synthetic CIGRE MV annual scenarios, three controllers, 720 warm-up + 8760 scored hourly intervals per seed. The source-generated scenario inputs and frozen runner are provided. The results are descriptive for these scenarios; no field data or external independent organisation validated the new controller. The independent audit is a separate numerical replay within this project.

- annual_seed_comparison.csv and annual_controller_comparison.csv: paired ENS and shortage hours (threshold 1e-6 MWh), temperatures and battery discharge.
- annual_energy_ledger.csv: 36 seed/policy/period rows, warmup/scored/whole conservation and SOC boundary sensitivity.
- qualification.json: 75 historical hourly ENS comparison groups matched, eight 12-hour restart trajectories matched; these are archived audit results, not claims that this public tree regenerates the lost original artifacts.
- gate.json: historical GT-231J decision, before candidate assembly.
- Remaining CSVs: panel exposure, stratified outcomes, conditional outage episode and demand threshold summaries, per-seed audits. Some incremental strata cover the three additional seeds only; refer to scope and coverage columns rather than treating every table as a four-seed aggregate.

Primary raw runner and later recovery checkpoints were separately replay-audited; recovery A/C/D original raw archive identities were lost, and regenerated records matched the archived ENS groups exactly. Private recovery payloads and hourly records are excluded. The summary audit recomputes consistency across included tables, not new solver runs, physical validation, or reconstruction of unavailable raw files. Historical data rights qualifications in THIRD_PARTY_NOTICES.md remain in force. New results derive from existing CIGRE reconstruction and synthetic stochastic scenarios, not new third-party raw datasets.

No controller promoted; lower aggregate ENS comes with more shortage hours. The reported panel cannot support population inference or production deployment.
