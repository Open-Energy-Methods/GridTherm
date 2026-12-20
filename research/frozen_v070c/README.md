# GridTherm v0.7.0-C — RTS-GMLC reduced adequacy benchmark

Independent research prototype. No operational ratings or accredited capacity claims. AI-assisted research; independently review before external submission.

Full upstream 2020 hourly profile benchmark: exact independent capacity convolution and 256 matched chronological generator/line availability paths for three load scales and three lossless transfer abstractions. Results computed in the connector runtime; independent Python reproduction and Julia/PRAS comparison pending. [Scope and report](research/rts_gmlc_adequacy_report.md).

```sh
python -m pytest -q
python -m gridtherm.rts_adequacy --fetch --samples 256
```

[Previous README](research/frozen_v070b/README.md). Preserve published raw external evidence on subsequent imports. No new GitHub changes.
