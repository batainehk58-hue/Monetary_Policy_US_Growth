"""High-frequency monetary policy shocks (run after estimation_code.py).

    python hf_shock.py <folder holding data_final.csv> <folder holding MPS_BauerSwanson_quarterly.csv>

Tests whether the rate puzzle of the recursive VECM is a problem of
identification. The orthogonalised monetary policy surprise of Bauer and
Swanson (2023), MPS_ORTH (monthly sums of FOMC-window surprises, Federal
Reserve Bank of San Francisco, update 2023), is summed to quarters and used
as the shock in local projections, 2003:Q1-2023:Q4:
y(t+h) - y(t-1) on the surprise, two lags of the six model variables as
controls, dummies for crisis quarters inside the projection window,
Newey-West standard errors with h+1 lags. Responses are scaled to a
one-standard-deviation surprise. The raw surprise MPS and a pre-2020 sample
are reported as checks.

Writes hf_shock_results.json and fig8_hf_shock.png into the first folder.
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
D = sys.argv[1]
DD = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(D.rstrip("/\\")), "data")
df = pd.read_csv(os.path.join(D, "data_final.csv"), index_col=0, parse_dates=True)
mps = pd.read_csv(os.path.join(DD, "MPS_BauerSwanson_quarterly.csv"), index_col=0, parse_dates=True)
NAMES = ["LGDP", "INF", "UNRATE", "LM2", "LWALCL", "SSR"]
crisis = pd.to_datetime(["2008-10-01", "2009-01-01", "2020-04-01", "2020-07-01"])
df["Z"] = mps["MPS_ORTH"].reindex(df.index)
df["Z_RAW"] = mps["MPS"].reindex(df.index)
SD = float(df["Z"].std()); SD_RAW = float(df["Z_RAW"].std())
SCALE = {"LGDP": 100.0, "UNRATE": 1.0, "INF": 1.0, "SSR": 1.0}


def lp(var, z="Z", sd=None, end=None, hmax=12):
    sd = SD if sd is None else sd
    idx = list(df.index); rows = []
    for h in range(hmax + 1):
        R = []
        for ti, t in enumerate(idx):
            if ti < 2 or ti + h >= len(idx) or pd.isna(df[z].iloc[ti]):
                continue
            if end is not None and t > pd.Timestamp(end):
                continue
            y = (df[var].iloc[ti + h] - df[var].iloc[ti - 1]) * SCALE[var]
            ctrl = np.concatenate([df[NAMES].iloc[ti - 1].values, df[NAMES].iloc[ti - 2].values])
            win = [float(idx[ti] <= c <= idx[ti + h]) for c in crisis]
            R.append([y, df[z].iloc[ti] / sd] + list(ctrl) + win)
        M = np.array(R)
        X = add_constant(M[:, 1:]); keep = X.std(0) > 0; keep[0] = True
        m = OLS(M[:, 0], X[:, keep]).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        b, se = float(m.params[1]), float(m.bse[1])
        rows.append(dict(h=h, beta=round(b, 6), se=round(se, 6), p=round(float(m.pvalues[1]), 6),
                         ci90=[round(b - 1.645 * se, 6), round(b + 1.645 * se, 6)], n=int(len(M))))
    return rows


OUT = {"sd_mps_orth_pp": round(SD, 4), "sd_mps_raw_pp": round(SD_RAW, 4),
       "n_quarters": int(df["Z"].notna().sum()),
       "first_quarter": str(df["Z"].first_valid_index().date()), "last_quarter": str(df["Z"].last_valid_index().date())}
for v in ["LGDP", "UNRATE", "INF", "SSR"]:
    OUT[v] = lp(v)
OUT["LGDP_raw"] = lp("LGDP", z="Z_RAW", sd=SD_RAW)
OUT["UNRATE_raw"] = lp("UNRATE", z="Z_RAW", sd=SD_RAW)
OUT["LGDP_pre2020"] = lp("LGDP", end="2019-10-01")
OUT["UNRATE_pre2020"] = lp("UNRATE", end="2019-10-01")
for k in ["LGDP", "UNRATE", "INF", "SSR", "LGDP_raw", "UNRATE_raw", "LGDP_pre2020", "UNRATE_pre2020"]:
    r = OUT[k]
    OUT[k + "_n_sig10_pos"] = sum(1 for x in r if x["p"] < 0.10 and x["beta"] > 0)
    OUT[k + "_n_sig10_neg"] = sum(1 for x in r if x["p"] < 0.10 and x["beta"] < 0)
    print(k, [(x["h"], x["beta"], x["ci90"], x["p"]) for x in r if x["h"] in (0, 2, 4, 6, 8, 10, 12)],
          "sig+", OUT[k + "_n_sig10_pos"], "sig-", OUT[k + "_n_sig10_neg"])
OUT["note"] = ("Bauer-Swanson (2023) orthogonalised monetary policy surprise MPS_ORTH, quarterly sum of monthly values, "
               "scaled to one standard deviation. LP of y(t+h)-y(t-1); LGDP in percent (x100), UNRATE, INF and SSR in "
               "percentage points; controls: two lags of the six VECM variables; crisis-window dummies; Newey-West SE "
               "with h+1 lags.")
json.dump(OUT, open(os.path.join(D, "hf_shock_results.json"), "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for a, key, ttl in [(ax[0], "LGDP", "Monetary policy surprise\n-> Real GDP (%)"),
                    (ax[1], "UNRATE", "Monetary policy surprise\n-> Unemployment (pp)")]:
    r_ = OUT[key]
    b_ = np.array([x["beta"] for x in r_])
    lo = np.array([x["ci90"][0] for x in r_]); hi = np.array([x["ci90"][1] for x in r_])
    a.fill_between(range(len(r_)), lo, hi, color="0.8", label="90% CI")
    a.plot(range(len(r_)), b_, "k-", lw=1.8, label="Local projection")
    a.axhline(0, color="k", lw=0.6)
    a.set_title(ttl, fontsize=8.5)
    a.set_xlabel("Quarters", fontsize=8); a.tick_params(labelsize=8)
ax[0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(D, "fig8_hf_shock.png"), dpi=300); plt.close(fig)
print("saved hf_shock_results.json and fig8_hf_shock.png")
