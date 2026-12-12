"""Term-premium channel (run after estimation_code.py).

    python term_premium.py <folder holding data_final.csv> <folder holding THREEFYTP10_quarterly.csv>

Tests the portfolio-balance prediction of Section 2: a balance-sheet expansion
should lower the term premium. The 10-year term premium of Kim and Wright
(FRED series THREEFYTP10, quarterly averages of daily data) is projected on
the recursive balance-sheet shock of the main VECM (total assets) and of the
securities-held-outright VECM, with the same design as the local projections
in extensions.py: y(t+h) - y(t-1) on the shock, two lags of the six model
variables and of the term premium as controls, dummies for crisis quarters
inside the projection window, Newey-West standard errors with h+1 lags.
A placebo projects the term premium on the recursive rate (SSR) shock.

Writes term_premium_results.json and fig7_term_premium.png into the first folder.
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.vector_ar.vecm import VECM
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
D = sys.argv[1]
DD = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(D.rstrip("/\\")), "data")
df = pd.read_csv(os.path.join(D, "data_final.csv"), index_col=0, parse_dates=True)
tp = pd.read_csv(os.path.join(DD, "THREEFYTP10_quarterly.csv"), index_col=0, parse_dates=True)["THREEFYTP10"]
ws = pd.read_csv(os.path.join(DD, "WSHOSHO_quarterly.csv"), index_col=0, parse_dates=True)["WSHOSHO"]
NAMES = ["LGDP", "INF", "UNRATE", "LM2", "LWALCL", "SSR"]
IMP = ["D_2008-10", "D_2009-01", "D_2020-04", "D_2020-07"]
K_AR, RANK = 2, 1
iW, iS = NAMES.index("LWALCL"), NAMES.index("SSR")
crisis = pd.to_datetime(["2008-10-01", "2009-01-01", "2020-04-01", "2020-07-01"])
df["TP"] = tp.reindex(df.index)
assert df["TP"].notna().all(), "term premium missing for some quarters"


def shocks(data):
    r = VECM(data[NAMES], k_ar_diff=K_AR, coint_rank=RANK, deterministic="ci", exog=data[IMP].values).fit()
    P = np.linalg.cholesky(np.asarray(r.sigma_u))
    e = np.linalg.solve(P, np.asarray(r.resid).T).T
    idx = data.index[K_AR + 1:]
    return r, pd.Series(e[:, iW], index=idx), pd.Series(e[:, iS], index=idx)


def lp(data, shock, var="TP", hmax=12):
    idx = list(data.index); rows = []
    for h in range(hmax + 1):
        recs = []
        for t in shock.index:
            ti = idx.index(t)
            if ti + h >= len(idx) or ti < 2:
                continue
            y = data[var].iloc[ti + h] - data[var].iloc[ti - 1]
            cols = NAMES + ["TP"]
            ctrl = np.concatenate([data[cols].iloc[ti - 1].values, data[cols].iloc[ti - 2].values])
            win = [float(idx[ti] <= c <= idx[ti + h]) for c in crisis]
            recs.append([y, shock[t]] + list(ctrl) + win)
        M = np.array(recs)
        X = add_constant(M[:, 1:]); keep = X.std(0) > 0; keep[0] = True
        m = OLS(M[:, 0], X[:, keep]).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        b, se = float(m.params[1]), float(m.bse[1])
        rows.append(dict(h=h, beta=round(b, 6), se=round(se, 6), p=round(float(m.pvalues[1]), 6),
                         ci90=[round(b - 1.645 * se, 6), round(b + 1.645 * se, 6)], n=int(len(M))))
    return rows


OUT = {}
res, sh_w, sh_s = shocks(df)
orth = res.irf(8).orth_irfs
assert abs(orth[8, NAMES.index("UNRATE"), iW] + 0.136) < 0.002, "baseline does not reproduce the paper"
dfs = df.copy(); dfs["LWALCL"] = np.log(ws.reindex(df.index))
res_s, sh_w_s, _ = shocks(dfs)
OUT["total_assets"] = lp(df, sh_w)
OUT["securities_held_outright"] = lp(dfs, sh_w_s)
OUT["placebo_rate_shock"] = lp(df, sh_s)
pre = df.loc[:"2019-10-01"].copy()
OUT["total_assets_pre2020"] = lp(df.loc[:"2019-10-01"], sh_w.loc[:"2019-10-01"])
for k, rows in OUT.items():
    print(k, [(r["h"], r["beta"], r["ci90"], r["p"]) for r in rows if r["h"] in (0, 1, 2, 4, 8, 12)])
OUT["note"] = ("Kim-Wright 10-year term premium (FRED THREEFYTP10), percentage points, quarterly average. "
               "LP of TP(t+h)-TP(t-1) on the recursive one-s.d. shock; controls: two lags of the six VECM "
               "variables and of TP; crisis-window dummies; Newey-West SE with h+1 lags.")
OUT["tp_sample_mean"] = round(float(df["TP"].mean()), 3)
OUT["tp_sample_sd"] = round(float(df["TP"].std()), 3)
json.dump(OUT, open(os.path.join(D, "term_premium_results.json"), "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for a, key, ttl in [(ax[0], "total_assets", "Balance-sheet shock (total assets)"),
                    (ax[1], "securities_held_outright", "Balance-sheet shock (securities held outright)")]:
    r_ = OUT[key]
    b_ = np.array([x["beta"] for x in r_]) * 100
    lo = np.array([x["ci90"][0] for x in r_]) * 100; hi = np.array([x["ci90"][1] for x in r_]) * 100
    a.fill_between(range(len(r_)), lo, hi, color="0.8", label="90% CI")
    a.plot(range(len(r_)), b_, "k-", lw=1.8, label="Local projection")
    a.axhline(0, color="k", lw=0.6)
    a.set_title(ttl + "\n-> 10-year term premium (bp)", fontsize=8.5)
    a.set_xlabel("Quarters", fontsize=8); a.tick_params(labelsize=8)
ax[0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(D, "fig7_term_premium.png"), dpi=300); plt.close(fig)
print("saved term_premium_results.json and fig7_term_premium.png")
