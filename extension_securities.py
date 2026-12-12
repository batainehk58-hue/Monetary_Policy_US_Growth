"""Robustness: replace total assets (WALCL) with securities held outright (WSHOSHO).

    python extension_securities.py <data folder> <output folder>

WSHOSHO excludes the Federal Reserve's lending and liquidity facilities, so it
measures asset purchases more narrowly than total assets.  The specification is
otherwise identical to the main model.  Appends to extensions_results.json.
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

warnings.filterwarnings("ignore")
DATA, OUTD = sys.argv[1], sys.argv[2]
df = pd.read_csv(os.path.join(OUTD, "data_final.csv"), index_col=0, parse_dates=True)
# Quarterly averages of the weekly FRED series WSHOSHO (Wednesday levels, millions of
# dollars), retrieved December 2026 from https://fred.stlouisfed.org/series/WSHOSHO
w = pd.read_csv(os.path.join(DATA, "WSHOSHO_quarterly.csv"))
w.columns = ["date", "WSHOSHO"]
w["date"] = pd.to_datetime(w["date"])
w["WSHOSHO"] = pd.to_numeric(w["WSHOSHO"], errors="coerce")
wq = w.set_index("date")["WSHOSHO"].resample("QS").mean()
df["LWSHO"] = np.log(wq.reindex(df.index))
assert df["LWSHO"].notna().all(), "WSHOSHO does not cover the sample"

IMP = ["D_2008-10", "D_2009-01", "D_2020-04", "D_2020-07"]
EX = df[IMP].values
NAMES = ["LGDP", "INF", "UNRATE", "LM2", "LWSHO", "SSR"]
K_AR, RANK, H, SEED, NBOOT = 2, 1, 20, 11, 500
iU, iQ, iY = NAMES.index("UNRATE"), NAMES.index("LWSHO"), NAMES.index("LGDP")


def fit(data):
    return VECM(data, k_ar_diff=K_AR, coint_rank=RANK, deterministic="ci", exog=EX).fit()


res = fit(df[NAMES])
o = res.irf(H).orth_irfs
jo = coint_johansen(df[NAMES], det_order=0, k_ar_diff=K_AR)

# recursive iid residual bootstrap, whole system re-estimated
Y = df[NAMES].values; T = len(Y); p = K_AR + 1
A = [np.asarray(a) for a in res.var_rep]
const = (res.alpha @ res.det_coef_coint).ravel()
dY = np.diff(Y, axis=0); dY0 = dY[K_AR:]; n = len(dY0)
ect = np.hstack([Y[K_AR:-1], np.ones((n, 1))]) @ np.vstack([res.beta, res.det_coef_coint])
Z = np.hstack([ect] + [dY[K_AR - i:len(dY) - i] for i in range(1, K_AR + 1)] + [EX[K_AR + 1:]])
b, *_ = np.linalg.lstsq(Z, dY0, rcond=None)
Phi = b[-EX.shape[1]:, :].T
E = np.asarray(res.resid); Ec = E - E.mean(0)
rng = np.random.default_rng(SEED)
bq = []
for _ in range(NBOOT):
    eps = Ec[rng.integers(0, len(Ec), len(Ec))]
    ys = np.zeros_like(Y); ys[:p] = Y[:p]
    for t in range(p, T):
        v = const.copy()
        for i in range(p):
            v = v + A[i] @ ys[t - 1 - i]
        ys[t] = v + Phi @ EX[t] + eps[t - p]
    try:
        rb = fit(pd.DataFrame(ys, index=df.index, columns=NAMES))
        bq.append(rb.irf(H).orth_irfs[:, iU, iQ])
    except Exception:
        pass
bq = np.array(bq)
d1 = df[["LWALCL", "LWSHO"]].diff().dropna()
r = dict(corr_levels=round(float(df.LWALCL.corr(df.LWSHO)), 3),
         corr_diffs=round(float(d1.LWALCL.corr(d1.LWSHO)), 3),
         trace_r0=[round(float(jo.lr1[0]), 2), round(float(jo.cvt[0, 1]), 2)],
         trace_r1=[round(float(jo.lr1[1]), 2), round(float(jo.cvt[1, 1]), 2)],
         shock_sd_pct=round(float(np.sqrt(np.linalg.cholesky(res.sigma_u)[iQ, iQ] ** 2) * 100), 2),
         qe_u4=round(float(o[4, iU, iQ]), 6), qe_u8=round(float(o[8, iU, iQ]), 6),
         qe_u_peak=round(float(o[:, iU, iQ].min()), 6),
         qe_u4_ci90=[round(float(np.percentile(bq[:, 4], 5)), 6), round(float(np.percentile(bq[:, 4], 95)), 6)],
         qe_u8_ci90=[round(float(np.percentile(bq[:, 8], 5)), 6), round(float(np.percentile(bq[:, 8], 95)), 6)],
         qe_y8_pct=round(float(o[8, iY, iQ] * 100), 3), reps=int(len(bq)))
print("securities held outright:", r)
fp = os.path.join(OUTD, "extensions_results.json")
J = json.load(open(fp))
J["securities_held_outright"] = r
json.dump(J, open(fp, "w"), indent=1)
