# Reliability trade-offs in distribution dispatch and transformer temperature forecasting

Abhijith Sivaprasadan, MIET · Independent technical report · 1 January 2027

[Read the paper](GridTherm_v1.0.1_Research_Report.pdf) · [LaTeX source](GridTherm_v1.0.1_Research_Report.tex) · [Reproduce the analysis](../../development/gt241/)

## Build the paper

Use pdfLaTeX with Latin Modern, microtype, booktabs, fancyhdr, caption, hyperref and PGFPlots 1.18 or later. Run twice from this directory. The bibliography is internal. Figures read [years.csv](years.csv) and [events.csv](events.csv) directly. These three inputs also work together in a standalone LaTeX project.

```sh
pdflatex -interaction=nonstopmode -halt-on-error GridTherm_v1.0.1_Research_Report.tex
pdflatex -interaction=nonstopmode -halt-on-error GridTherm_v1.0.1_Research_Report.tex
```

Use a temporary copy when rebuilding. The [release manifest](../manifest_v101.sha256) identifies the published PDF. TeX versions, fonts and timestamps can change its bytes. The two figure tables contain paired annual differences and signed LV forecast errors with interval radii. To check the plotted numbers from the repository root run `python development/gt241/analyse.py`.

## Revision record

The [first edition](../GridTherm_v1.0.0_Research_Report.pdf) and [original text](../GridTherm_reliability_report.md) remain available. Table 1 now uses the [archived upper percentile](../../development/gt234/summary.csv) of 17.75 hours for adaptive H(0.01). The first edition repeated 18.44 from the preceding row. The original simulations and bootstrap estimates have not changed.

The new analysis separates the reference controller's use of observations, reports sensitivity to individual years and stored energy, and distinguishes forecast misses during loading and unloading. The research record includes [third-party data notices](../../THIRD_PARTY_NOTICES.md).
