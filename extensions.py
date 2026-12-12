"""Methodological extensions to the main VECM (run after estimation_code.py).

    python extensions.py <folder holding data_final.csv>

Adds, on exactly the main specification (six variables, k = 2 lagged
differences, rank 1, restricted constant, four crisis impulse dummies):

  A. Sign-restricted identification of a conventional (rate) shock and a
     balance-sheet (QE) shock, leaving output and unemployment unrestricted.
     Uncertainty combines sampling (recursive residual bootstrap of the reduced
     form) and identification (random orthogonal rotations).
  B. Local projections (Jorda, 2005) of unemployment and output on the
     identified balance-sheet shock, with Newey-West standard errors.
  C. A pre-pandemic subsample, 2003:Q1-2019:Q4.
  D. Likelihood-ratio tests of weak exogeneity (alpha_j = 0) for every variable.
  E. The Reinsel-Ahn small-sample correction of the Johansen trace statistics.

Writes extensions_results.json and fig5/fig6 into the same folder.
"""
import sys, os, json, warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(D, "data_final.csv"), index_col=0, parse_dates=True)
SUFFIX = ""
if len(sys.argv) > 2 and sys.argv[2] == "securities":
    # same analysis with securities held outright (WSHOSHO) as the balance-sheet measure
    _w = pd.read_csv(os.path.join(os.path.dirname(D.rstrip("/\\")), "data", "WSHOSHO_quarterly.csv"),
                     index_col=0, parse_dates=True)
    df["LWALCL"] = np.log(_w["WSHOSHO"].reindex(df.index))
    SUFFIX = "_securities"
NAMES = ["LGDP", "INF", "UNRATE", "LM2", "LWALCL", "SSR"]
IMP = ["D_2008-10", "D_2009-01", "D_2020-04", "D_2020-07"]
K_AR, RANK, H, SEED = 2, 1, 20, 11
NBOOT = 500
iY, iP, iU, iM, iW, iS = (NAMES.index(v) for v in NAMES)
Kd = len(NAMES)
OUT = {}


def fit(data, exog, k=K_AR, r=RANK):
    return VECM(data, k_ar_diff=k, coint_rank=r, deterministic="ci", exog=exog).fit()


def get_phi(r, Y, exog):
    Phi = getattr(r, "exog_coefs", None)
    if Phi is None:
        dY = np.diff(Y, axis=0); dY0 = dY[K_AR:]; n = len(dY0)
        ect = np.hstack([Y[K_AR:-1], np.ones((n, 1))]) @ np.vstack([r.beta, r.det_coef_coint])
        Z = np.hstack([ect] + [dY[K_AR - i:len(dY) - i] for i in range(1, K_AR + 1)]
                      + [exog[K_AR + 1:]])
        b, *_ = np.linalg.lstsq(Z, dY0, rcond=None)
        Phi = b[-exog.shape[1]:, :].T
    Phi = np.asarray(Phi)
    if Phi.shape != (Y.shape[1], exog.shape[1]):
        Phi = Phi.T if Phi.T.shape == (Y.shape[1], exog.shape[1]) else Phi.reshape(Y.shape[1], exog.shape[1])
    return Phi


def reduced_form_draws(data, exog, nboot, seed):
    """Recursive iid residual bootstrap, re-estimating the whole VECM each time.
    Returns the point fit and a list of (MA coefficients, Sigma_u)."""
    r0 = fit(data, exog)
    Y = data.values; T = len(Y); p = K_AR + 1
    A = [np.asarray(a) for a in r0.var_rep]
    const = (r0.alpha @ r0.det_coef_coint).ravel()
    Phi = get_phi(r0, Y, exog)
    E = np.asarray(r0.resid); Ec = E - E.mean(0)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(nboot):
        eps = Ec[rng.integers(0, len(Ec), len(Ec))]
        ys = np.zeros_like(Y); ys[:p] = Y[:p]
        for t in range(p, T):
            v = const.copy()
            for i in range(p):
                v = v + A[i] @ ys[t - 1 - i]
            ys[t] = v + Phi @ exog[t] + eps[t - p]
        try:
            rb = fit(pd.DataFrame(ys, index=data.index, columns=data.columns), exog)
            draws.append((rb.irf(H).irfs, np.asarray(rb.sigma_u)))
        except Exception:
            pass
    return r0, draws


# --------------------------------------------------------------------------
# baseline (must reproduce the paper)
# --------------------------------------------------------------------------
EX = df[IMP].values
res, draws = reduced_form_draws(df[NAMES], EX, NBOOT, SEED)
orth = res.irf(H).orth_irfs
base = dict(qe_u4=float(orth[4, iU, iW]), qe_u8=float(orth[8, iU, iW]),
            ssr_y8=float(orth[8, iY, iS]))
print("baseline (Cholesky):", {k: round(v, 4) for k, v in base.items()})
if not SUFFIX:
    assert abs(base["qe_u8"] + 0.136) < 0.002, "baseline does not reproduce the paper"
OUT["baseline"] = base
OUT["n_boot_draws"] = len(draws)

# --------------------------------------------------------------------------
# A. sign restrictions
# --------------------------------------------------------------------------
HR = 2                                     # restrictions hold on impact and at h = 1
MP = [(iS, +1), (iM, -1), (iP, -1)]        # rate tightening: SSR up, M2 down, inflation down
QE = [(iW, +1), (iS, -1)]                  # balance-sheet expansion: assets up, SSR not up


def ok(resp, spec):                        # resp: (HR, K) responses to one shock
    return all(np.all(resp[:, v] * s >= 0) for v, s in spec)


def identify(Psi, Sig, rng, max_tries=20000, block=False):
    """block=False: pure sign restrictions (any rotation of the Cholesky factor).
    block=True: the macro block (LGDP, INF, UNRATE) keeps its recursive position,
    so policy shocks have no within-quarter effect on it, and only the policy block
    (LM2, LWALCL, SSR) is rotated; within that block, signs do the identifying."""
    P = np.linalg.cholesky(Sig)
    for _ in range(max_tries):
        if block:
            q3, r3 = np.linalg.qr(rng.standard_normal((3, 3)))
            Qm = np.eye(Kd); Qm[3:, 3:] = q3 @ np.diag(np.sign(np.diag(r3)))
        else:
            Qm, R = np.linalg.qr(rng.standard_normal((Kd, Kd)))
            Qm = Qm @ np.diag(np.sign(np.diag(R)))
        B = P @ Qm
        Rh = np.einsum("hij,jk->hik", Psi[:HR], B)
        mp = qe = None
        cols = range(3, Kd) if block else range(Kd)
        for k in cols:
            for s in (1, -1):
                if mp is None and ok(Rh[:, :, k] * s, MP):
                    mp = (k, s)
        for k in cols:
            if mp is not None and k == mp[0]:
                continue
            for s in (1, -1):
                if qe is None and ok(Rh[:, :, k] * s, QE):
                    qe = (k, s)
        if mp is not None and qe is not None:
            full = np.einsum("hij,jk->hik", Psi, B)
            return full[:, :, mp[0]] * mp[1], full[:, :, qe[0]] * qe[1]
    return None


rng = np.random.default_rng(SEED)
Psi0, Sig0 = res.irf(H).irfs, np.asarray(res.sigma_u)
ident_set = [identify(Psi0, Sig0, rng) for _ in range(1000)]
ident_set = [x for x in ident_set if x is not None]
joint = []
for Psi_b, Sig_b in draws:
    x = identify(Psi_b, Sig_b, rng)
    if x is not None:
        joint.append(x)
print(f"sign restrictions: {len(ident_set)} accepted at the point estimate, "
      f"{len(joint)} of {len(draws)} bootstrap draws")


def summ(arr):
    q = np.percentile(arr, [5, 16, 50, 84, 95])
    return dict(median=round(float(q[2]), 6), ci68=[round(float(q[1]), 6), round(float(q[3]), 6)],
                ci90=[round(float(q[0]), 6), round(float(q[4]), 6)],
                share_negative=round(float(np.mean(arr < 0)), 3))


SR = {}
for lab, sh, var, hs in [("QE->UNRATE", 1, iU, [4, 8]), ("QE->LGDP", 1, iY, [8]),
                         ("QE->LWALCL", 1, iW, [0]), ("QE->SSR", 1, iS, [0]),
                         ("MP->LGDP", 0, iY, [8]), ("MP->UNRATE", 0, iU, [8]),
                         ("MP->INF", 0, iP, [8]), ("MP->SSR", 0, iS, [0])]:
    for h in hs:
        a_set = np.array([x[sh][h, var] for x in ident_set])
        a_joint = np.array([x[sh][h, var] for x in joint])
        SR[f"{lab}@{h}"] = dict(identified_set=summ(a_set), sampling_and_identification=summ(a_joint))
        print(f"  {lab}@{h}: set median {np.median(a_set):+.4f} "
              f"[{np.percentile(a_set,16):+.4f},{np.percentile(a_set,84):+.4f}] | joint median "
              f"{np.median(a_joint):+.4f} 90% [{np.percentile(a_joint,5):+.4f},{np.percentile(a_joint,95):+.4f}]"
              f" P(<0)={np.mean(a_joint<0):.2f}")
joint_b = [x for x in (identify(Pb, Sb, rng, block=True) for Pb, Sb in draws) if x is not None]
set_b = [x for x in (identify(Psi0, Sig0, rng, block=True) for _ in range(1000)) if x is not None]
SRB = {}
for lab, sh, var, hs in [("QE->UNRATE", 1, iU, [4, 8]), ("QE->LGDP", 1, iY, [8]),
                         ("MP->LGDP", 0, iY, [8]), ("MP->UNRATE", 0, iU, [8]), ("MP->INF", 0, iP, [8])]:
    for h in hs:
        a_set = np.array([x[sh][h, var] for x in set_b])
        a_joint = np.array([x[sh][h, var] for x in joint_b])
        SRB[f"{lab}@{h}"] = dict(identified_set=summ(a_set), sampling_and_identification=summ(a_joint))
        print(f"  [block] {lab}@{h}: set median {np.median(a_set):+.4f} "
              f"[{np.percentile(a_set,16):+.4f},{np.percentile(a_set,84):+.4f}] | joint median "
              f"{np.median(a_joint):+.4f} 90% [{np.percentile(a_joint,5):+.4f},{np.percentile(a_joint,95):+.4f}]"
              f" P(<0)={np.mean(a_joint<0):.2f}")
OUT["sign_restrictions_block"] = dict(accepted_point=len(set_b), accepted_boot=len(joint_b), results=SRB)
OUT["sign_restrictions"] = dict(restrictions=dict(
    MP="SSR >= 0, LM2 <= 0, INF <= 0 at h = 0,1; output, unemployment, balance sheet unrestricted",
    QE="LWALCL >= 0, SSR <= 0 at h = 0,1; output, unemployment, M2, inflation unrestricted"),
    accepted_point=len(ident_set), accepted_boot=len(joint), results=SR)

# --------------------------------------------------------------------------
# B. local projections on the identified (Cholesky) balance-sheet shock
# --------------------------------------------------------------------------
u = np.asarray(res.resid)
Pc = np.linalg.cholesky(np.asarray(res.sigma_u))
eps = np.linalg.solve(Pc, u.T).T
shock = pd.Series(eps[:, iW], index=df.index[K_AR + 1:], name="shock")
crisis = pd.to_datetime(["2008-10-01", "2009-01-01", "2020-04-01", "2020-07-01"])
LP = {}
idx = list(df.index)
for var, scale in [("UNRATE", 1.0), ("LGDP", 100.0)]:
    rows = []
    for h in range(0, 13):
        recs = []
        for t in shock.index:
            ti = idx.index(t)
            if ti + h >= len(idx) or ti < 2:
                continue
            y = (df[var].iloc[ti + h] - df[var].iloc[ti - 1]) * scale
            ctrl = np.concatenate([df[NAMES].iloc[ti - 1].values, df[NAMES].iloc[ti - 2].values])
            win = [float(idx[ti] <= c <= idx[ti + h]) for c in crisis]
            recs.append([y, shock[t]] + list(ctrl) + win)
        M = np.array(recs)
        X = add_constant(M[:, 1:])
        keep = X.std(0) > 0
        keep[0] = True
        m = OLS(M[:, 0], X[:, keep]).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        b, se = float(m.params[1]), float(m.bse[1])
        rows.append(dict(h=h, beta=round(b, 6), se=round(se, 6),
                         ci90=[round(b - 1.645 * se, 6), round(b + 1.645 * se, 6)], n=int(len(M))))
    LP[var] = rows
    print(f"LP {var}:", [(r['h'], r['beta'], r['ci90']) for r in rows if r['h'] in (4, 8, 12)])
OUT["local_projections"] = dict(
    note="y(t+h) - y(t-1) on the Cholesky balance-sheet shock; controls: two lags of all six "
         "variables in levels and dummies for crisis quarters inside the projection window; "
         "Newey-West SEs with h+1 lags. LGDP in percent.", results=LP)

# --------------------------------------------------------------------------
# C. pre-pandemic subsample
# --------------------------------------------------------------------------
sub = df.loc[:"2019-10-01"]
EXs = sub[["D_2008-10", "D_2009-01"]].values
jo_s = coint_johansen(sub[NAMES], det_order=0, k_ar_diff=K_AR)
res_s, draws_s = reduced_form_draws(sub[NAMES], EXs, NBOOT, SEED)
o_s = res_s.irf(H).orth_irfs
bq = np.array([np.einsum("hij,jk->hik", Pz[:9], np.linalg.cholesky(Sz))[:, iU, iW] for Pz, Sz in draws_s])
SUB = dict(n=int(len(sub)),
           trace=[[round(float(jo_s.lr1[i]), 2), round(float(jo_s.cvt[i, 1]), 2)] for i in range(Kd)],
           qe_u4=round(float(o_s[4, iU, iW]), 6), qe_u8=round(float(o_s[8, iU, iW]), 6),
           qe_u8_ci90=[round(float(np.percentile(bq[:, 8], 5)), 6), round(float(np.percentile(bq[:, 8], 95)), 6)],
           qe_u4_ci90=[round(float(np.percentile(bq[:, 4], 5)), 6), round(float(np.percentile(bq[:, 4], 95)), 6)],
           ssr_y8=round(float(o_s[8, iY, iS]), 6))
print("subsample 2003-2019:", SUB)
OUT["subsample_2003_2019"] = SUB

# --------------------------------------------------------------------------
# D. weak exogeneity LR tests;  E. Reinsel-Ahn trace correction
# --------------------------------------------------------------------------
def jo_mats(data, exog, k=K_AR):
    Y = data.values; dY = np.diff(Y, axis=0); dY0 = dY[k:]; n = len(dY0)
    y1 = np.hstack([Y[k:-1], np.ones((n, 1))])
    Z = np.hstack([dY[k - i:len(dY) - i] for i in range(1, k + 1)] + [exog[k + 1:]])
    rz = lambda M: M - Z @ np.linalg.lstsq(Z, M, rcond=None)[0]
    return rz(dY0), rz(y1)


def eig_lam(R0, R1):
    n = len(R0)
    S00, S11, S01 = R0.T @ R0 / n, R1.T @ R1 / n, R0.T @ R1 / n
    lam = np.linalg.eigvals(np.linalg.solve(S11, S01.T @ np.linalg.solve(S00, S01)))
    return np.sort(np.real(lam))[::-1]


R0, R1 = jo_mats(df[NAMES], EX)
n = len(R0)
lam = eig_lam(R0, R1)
WE = {}
for j, v in enumerate(NAMES):
    b = R0[:, [j]]
    pr = lambda M: M - b @ np.linalg.lstsq(b, M, rcond=None)[0]
    lam_r = eig_lam(pr(np.delete(R0, j, axis=1)), pr(R1))
    LR = n * float(np.sum(np.log((1 - lam_r[:RANK]) / (1 - lam[:RANK]))))
    WE[v] = dict(LR=round(LR, 2), p=round(float(stats.chi2.sf(LR, RANK)), 3))
print("weak exogeneity LR (chi2(1)):", WE)
OUT["weak_exogeneity"] = WE

jo = coint_johansen(df[NAMES], det_order=0, k_ar_diff=K_AR)
fac = (n - Kd * (K_AR + 1)) / n
RA = [dict(r=i, trace=round(float(jo.lr1[i]), 2), corrected=round(float(jo.lr1[i] * fac), 2),
           cv5=round(float(jo.cvt[i, 1]), 2)) for i in range(Kd)]
print(f"Reinsel-Ahn factor {fac:.3f}:", [(x['r'], x['corrected'], x['cv5']) for x in RA[:3]])
OUT["reinsel_ahn"] = dict(factor=round(fac, 4), rows=RA)

# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
hh = np.arange(H + 1)
fig, ax = plt.subplots(2, 2, figsize=(9, 6.5))
panels = [(1, iU, "Balance-sheet shock -> Unemployment (pp)", 1, orth[:, iU, iW]),
          (1, iY, "Balance-sheet shock -> Real GDP (%)", 100, orth[:, iY, iW]),
          (0, iY, "Rate shock -> Real GDP (%)", 100, orth[:, iY, iS]),
          (0, iP, "Rate shock -> Core PCE inflation (pp)", 1, orth[:, iP, iS])]
for a, (sh, var, ttl, sc, chol) in zip(ax.ravel(), panels):
    A_ = np.array([x[sh][:, var] for x in joint]) * sc
    a.fill_between(hh, np.percentile(A_, 5, 0), np.percentile(A_, 95, 0), color="0.85", label="90%")
    a.fill_between(hh, np.percentile(A_, 16, 0), np.percentile(A_, 84, 0), color="0.65", label="68%")
    a.plot(hh, np.median(A_, 0), "k-", lw=1.8, label="Sign restrictions (median)")
    Ab = np.array([x[sh][:, var] for x in joint_b]) * sc
    a.plot(hh, np.median(Ab, 0), "k:", lw=1.6, label="Block-recursive + signs (median)")
    a.plot(hh, chol * sc, "k--", lw=1.2, label="Recursive (baseline)")
    a.axhline(0, color="k", lw=0.6)
    a.set_title(ttl, fontsize=9); a.set_xlabel("Quarters", fontsize=8); a.tick_params(labelsize=8)
ax[0, 0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(D, "fig5_sign_restrictions" + SUFFIX + ".png"), dpi=300); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for a, var, ttl, sc, chol in [(ax[0], "UNRATE", "Unemployment (pp)", 1, orth[:13, iU, iW]),
                              (ax[1], "LGDP", "Real GDP (%)", 100, orth[:13, iY, iW])]:
    r_ = LP[var]
    b_ = np.array([x["beta"] for x in r_]); lo = np.array([x["ci90"][0] for x in r_]); hi = np.array([x["ci90"][1] for x in r_])
    a.fill_between(range(13), lo, hi, color="0.8", label="LP 90% CI")
    a.plot(range(13), b_, "k-", lw=1.8, label="Local projection")
    a.plot(range(13), chol * sc, "k--", lw=1.2, label="VECM (baseline)")
    a.axhline(0, color="k", lw=0.6); a.set_title("Balance-sheet shock -> " + ttl, fontsize=9)
    a.set_xlabel("Quarters", fontsize=8); a.tick_params(labelsize=8)
ax[0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(D, "fig6_local_projections" + SUFFIX + ".png"), dpi=300); plt.close(fig)

json.dump(OUT, open(os.path.join(D, "extensions_results" + SUFFIX + ".json"), "w"), indent=1)
print("saved extensions_results.json, fig5_sign_restrictions.png, fig6_local_projections" + SUFFIX + ".png")

