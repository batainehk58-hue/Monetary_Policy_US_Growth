# Monetary Policy Tools and U.S. Economic Growth

Replication package for:

> Batayneh, K. *Monetary Policy Tools and U.S. Economic Growth: A Shadow-Rate Vector Error Correction Analysis, 2003–2025.*

The script estimates a six-variable VECM on quarterly U.S. data (2003:Q1–2025:Q4), with the Wu–Xia shadow rate as the policy stance and four crisis impulse dummies (2008:Q4, 2009:Q1, 2020:Q2, 2020:Q3). It reproduces every table, figure and number in the paper, and ends with an automated check list (267 checks) that compares each reported number with the estimated objects.

## Contents

| Path | Description |
|---|---|
| `estimation_code.py` | Full estimation script: data construction, unit-root and cointegration tests, VECM, impulse responses, variance decomposition, Granger causality, robustness checks, bootstrap (iid and wild) and figures |
| `data/GDPC1.csv` | Real GDP (FRED) |
| `data/UNRATE.csv` | Civilian unemployment rate (FRED) |
| `data/DPCCRV1Q225SBEA.csv` | Core PCE inflation (FRED) |
| `data/M2SL.csv` | M2 money stock (FRED) |
| `data/WALCL.csv` | Federal Reserve total assets (FRED) |
| `data/FEDFUNDS.csv` | Effective federal funds rate (FRED) |
| `data/WuXiaShadowRate.xlsx` | Wu–Xia shadow federal funds rate (Federal Reserve Bank of Atlanta) |
| `extensions.py` | Sign-restricted identification, local projections, pre-2020 subsample, weak-exogeneity LR tests and the Reinsel–Ahn trace correction (run after `estimation_code.py`; add the argument `securities` to use securities held outright) |
| `extension_securities.py` | Main model with securities held outright (WSHOSHO) in place of total assets |
| `data/WSHOSHO_quarterly.csv` | Securities held outright, quarterly averages of the weekly FRED series WSHOSHO (retrieved December 2026) |
| `term_premium.py` | Local projections of the Kim–Wright 10-year term premium on the recursive balance-sheet shock (total assets, securities held outright, pre-2020 sample) with a rate-shock placebo |
| `data/THREEFYTP10_quarterly.csv` | Kim–Wright 10-year term premium, quarterly averages of the daily FRED series THREEFYTP10 (retrieved December 2026) |
| `output/extensions_results*.json`, `output/fig5_*.png`, `output/fig6_*.png` | Results and figures of the extensions |
| `output/term_premium_results.json`, `output/fig7_term_premium.png` | Results and Figure 7 of the term-premium test |
| `hf_shock.py` | Local projections of real GDP, unemployment, inflation and the shadow rate on the high-frequency monetary policy surprise of Bauer and Swanson (2023) |
| `data/MPS_BauerSwanson_quarterly.csv` | Bauer–Swanson monetary policy surprises MPS and MPS_ORTH (update 2023), quarterly sums of the monthly series (Federal Reserve Bank of San Francisco, retrieved December 2026) |
| `output/hf_shock_results.json`, `output/fig8_hf_shock.png` | Results and Figure 8 of the high-frequency test |
| `output/data_final.csv` | Quarterly estimation dataset built by the script |
| `output/results_final.json` | All estimated results and the check list |
| `output/orth_SSR.npy`, `output/orth_FFR.npy` | Orthogonalised impulse responses (main and nominal-rate models) |
| `output/fig1`–`fig4` `.png` | Figures 1–4 of the paper |

## Data sources

- Federal Reserve Bank of St. Louis, Federal Reserve Economic Data (FRED): https://fred.stlouisfed.org (retrieved July 2026).
- Federal Reserve Bank of Atlanta, Wu–Xia shadow federal funds rate: https://www.atlantafed.org/research-and-data/data/wu-xia-shadow-federal-funds-rate. The series ends in February 2022; the script splices it with the effective federal funds rate thereafter.
- Federal Reserve Bank of San Francisco, Monetary Policy Surprises: https://www.frbsf.org/research-and-insights/data-and-indicators/monetary-policy-surprises/ (update 2023). Bauer, M. D. and Swanson, E. T. (2023), "A reassessment of monetary policy surprises and high-frequency identification", *NBER Macroeconomics Annual* 37: 87–155.
- Wu, J. C. and Xia, F. D. (2016), "Measuring the macroeconomic impact of monetary policy at the zero lower bound", *Journal of Money, Credit and Banking* 48(2–3): 253–291.

## How to run

Requirements: Python 3.10 or later, and the packages in `requirements.txt`. The results in the paper were produced with statsmodels 0.14.6; other versions may change some numbers slightly.

```
pip install -r requirements.txt
python estimation_code.py data
python extensions.py data
python extensions.py data securities
python extension_securities.py data data
python term_premium.py data data
python hf_shock.py data data
```

Run the commands from the repository root, in this order. The argument is the folder holding the input data. Output files (`data_final.csv`, `results_final.json`, `extensions_results*.json`, `.npy` arrays and figures) are written into that same folder; the `output/` folder holds a copy of a complete run. The main bootstrap uses 1,000 replications and the extensions 500, all with seed 11, so a full run takes several minutes.

The extensions (Section 5.8 of the paper) report: sign-restricted identification of a rate shock and a balance-sheet shock, with output and unemployment unrestricted; local projections on the recursive balance-sheet shock; a pre-pandemic sample (2003:Q1–2019:Q4); likelihood-ratio tests of weak exogeneity; the Reinsel–Ahn small-sample correction of the Johansen trace test; and the main model with securities held outright in place of total assets.

`term_premium.py` (Section 5.9 of the paper) tests whether a balance-sheet expansion lowers the 10-year term premium of Kim and Wright (2005). It projects the change in the term premium at horizons 0–12 on the recursive balance-sheet shock, with the same controls, crisis dummies and Newey–West errors as the local projections in `extensions.py`.

`hf_shock.py` (Section 5.10) replaces the recursive rate shock with the orthogonalised monetary policy surprise of Bauer and Swanson (2023), summed to quarters (2003:Q1–2023:Q4) and scaled to one standard deviation, and projects real GDP, unemployment, inflation and the shadow rate on it with the same design.

## License

Code is released under the MIT License. The data are public series from FRED, the Federal Reserve Bank of Atlanta and the Federal Reserve Bank of San Francisco and remain subject to their providers' terms.
