"""Audit kesetaraan aturan triase hs-CRP lima butir — metode identik dengan audit_kesetaraan_hsys.ipynb,
dijalankan terpisah pada IFLS-4 (2007) dan IFLS-5 (2014).
Pemakaian: python audit_two_waves.py <crp_ifls5_model.csv> <crp_ifls4_model.csv> <out_folder>
"""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy.optimize import brentq
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
F14, F07, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(OUT, exist_ok=True)
SEED, REP, NB, THR_LOW = 42, 3, 500, 0.10
THR = float(os.environ.get("THR", "0.155"))
FIVE = ["bmi", "female", "age", "srh_poor", "urban"]
REGION = {1: "Sumatra", 3: "Java", 5: "Bali–Nusa Tenggara", 6: "Kalimantan", 7: "Sulawesi"}
REF = {"Sex": "Female", "Age group": "15–39", "Residence": "Urban", "Expenditure": "Richest 40%", "Region": "Java"}

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def model():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("m", LogisticRegression(class_weight="balanced", max_iter=2000))])
def fit_platt(p, yt):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), yt)
    return lambda s: lr.predict_proba(logit(s).reshape(-1, 1))[:, 1]
def citl_slope(yt, pp):
    lp = logit(pp)
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), yt).coef_[0][0]
    citl = brentq(lambda a: (1 / (1 + np.exp(-(lp + a)))).mean() - yt.mean(), -10, 10)
    return citl, slope

def run(path, hhcol, wave):
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(path, dtype={"pidlink": str, hhcol: str})
    y, g = df.crp_high.values.astype(int), df[hhcol].values
    X = df[FIVE].astype(float)
    prov = pd.to_numeric(df.province, errors="coerce")
    q = pd.qcut(df.lnpce.rank(method="first"), 5, labels=False) + 1
    G = {"Sex": df.female.map({0: "Male", 1: "Female"}),
         "Age group": pd.cut(df.age, [0, 39, 59, 200], labels=["15–39", "40–59", "≥60"]).astype(str),
         "Residence": df.urban.map({0: "Rural", 1: "Urban"}),
         "Expenditure": q.map({1: "Poorest 40%", 2: "Poorest 40%", 3: "Middle 20%", 4: "Richest 40%", 5: "Richest 40%"}),
         "Region": (prov // 10).map(REGION).fillna("Other")}
    # --- prediksi OOF terkalibrasi (rumah tangga sebagai grup) ---
    P = np.zeros((REP, len(y)))
    for r in range(REP):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + r)
        for tr, te in cv.split(X, y, g):
            m = model().fit(X.iloc[tr], y[tr])
            inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
            pin = np.zeros(len(tr))
            for a, b in inner.split(X.iloc[tr], y[tr], g[tr]):
                pin[b] = model().fit(X.iloc[tr].iloc[a], y[tr][a]).predict_proba(X.iloc[tr].iloc[b])[:, 1]
            P[r, te] = fit_platt(pin, y[tr])(m.predict_proba(X.iloc[te])[:, 1])
    p = P.mean(0)
    HH = pd.Series(g); uniq = HH.unique(); ix = HH.groupby(HH).indices
    BOOT = [np.concatenate([ix[h] for h in rng.choice(uniq, len(uniq))]) for _ in range(NB)]
    fnr = lambda m, t=THR: ((p[m] < t) & (y[m] == 1)).sum() / max(y[m].sum(), 1) * 100
    # --- keseluruhan ---
    f = p >= THR; ci, sl = citl_slope(y, p)
    overall = {"Wave": wave, "n": len(y), "Households": len(uniq), "Cases": int(y.sum()), "Prevalence (%)": y.mean() * 100,
               "AUC": roc_auc_score(y, p), "O/E": y.mean() / p.mean(), "Calibration intercept": ci, "Calibration slope": sl,
               "Flagged (%)": f.mean() * 100, "Sensitivity (%)": 100 - fnr(np.ones(len(y), bool)),
               "Tests avoided per 1000": (1 - f.mean()) * 1000}
    aucb = [roc_auc_score(y[b], p[b]) for b in BOOT[:300]]
    overall["AUC 95% CI"] = f"{np.percentile(aucb, 2.5):.3f}–{np.percentile(aucb, 97.5):.3f}"
    # --- per kelompok ---
    rows, gaps = [], []
    for attr, lab in G.items():
        lab = lab.values
        for grp in [x for x in pd.unique(lab) if x not in ("Other", "nan")]:
            m = lab == grp
            bs = [fnr(b[m[b]]) if False else (((p[b][m[b]] < THR) & (y[b][m[b]] == 1)).sum() / max(y[b][m[b]].sum(), 1) * 100)
                  for b in BOOT[:300]]
            rows.append({"Wave": wave, "Attribute": attr, "Group": grp, "n": int(m.sum()), "Cases": int(y[m].sum()),
                         "Prevalence (%)": y[m].mean() * 100,
                         "AUC": roc_auc_score(y[m], p[m]) if 0 < y[m].sum() < m.sum() else np.nan,
                         "FNR (%)": fnr(m), "FNR 95% CI": f"{np.percentile(bs, 2.5):.1f}–{np.percentile(bs, 97.5):.1f}",
                         "Flagged (%)": (p[m] >= THR).mean() * 100, "O/E": y[m].mean() / p[m].mean()})
        ref = REF[attr]
        for grp in [x for x in pd.unique(lab) if x not in ("Other", "nan", ref)]:
            def gap(ii):
                a, r_ = ii[lab[ii] == grp], ii[lab[ii] == ref]
                fa = ((p[a] < THR) & (y[a] == 1)).sum() / max(y[a].sum(), 1)
                fr = ((p[r_] < THR) & (y[r_] == 1)).sum() / max(y[r_].sum(), 1)
                return (fa - fr) * 100
            est = gap(np.arange(len(y))); bs = np.array([gap(b) for b in BOOT])
            gaps.append({"Wave": wave, "Attribute": attr, "Comparison": f"{grp} vs {ref}", "FNR gap (pp)": est,
                         "95% CI": f"{np.percentile(bs, 2.5):.1f} to {np.percentile(bs, 97.5):.1f}",
                         "p (bootstrap)": 2 * min((bs <= 0).mean(), (bs >= 0).mean())})
    # --- mekanisme ---
    mech = []
    for attr in ["Sex", "Residence", "Age group"]:
        lab = G[attr].values
        for grp in [x for x in pd.unique(lab) if x != "nan"]:
            m = (lab == grp) & (y == 1)
            mech.append({"Wave": wave, "Attribute": attr, "Group": grp, "Cases": int(m.sum()),
                         "Mean BMI in cases": df.bmi[m].mean(), "Cases with BMI <23 (%)": (df.bmi[m] < 23).mean() * 100,
                         "Mean predicted risk in cases": p[m].mean()})
    Z = (X - X.mean()) / X.std(); Z["bmi_x_male"] = Z.bmi * (1 - df.female)
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(Z.fillna(0), y)
    coef = dict(zip(Z.columns, lr.coef_[0]))
    inter = {"Wave": wave, "Std coef BMI": coef["bmi"], "Std coef BMI x male": coef["bmi_x_male"]}
    # --- mitigasi E1: ambang 0,10 untuk laki-laki ---
    male = G["Sex"].values == "Male"
    flagE = np.where(male, p >= THR_LOW, p >= THR)
    def fnr_flag(fl, m): return (~fl[m & (y == 1)]).mean() * 100
    base_tests, base_found = f.sum(), (f & (y == 1)).sum()
    e_tests, e_found = flagE.sum(), (flagE & (y == 1)).sum()
    mit = {"Wave": wave, "FNR men, national (%)": fnr_flag(f, male), "FNR women (%)": fnr_flag(f, ~male),
           "Gap national (pp)": fnr_flag(f, male) - fnr_flag(f, ~male),
           "FNR men, E1 (%)": fnr_flag(flagE, male), "Gap E1 (pp)": fnr_flag(flagE, male) - fnr_flag(flagE, ~male),
           "Extra tests per 1000": (e_tests - base_tests) / len(y) * 1000,
           "Extra cases per 1000": (e_found - base_found) / len(y) * 1000,
           "Tests per extra case": (e_tests - base_tests) / max(e_found - base_found, 1)}
    df["p_oof"] = p
    return overall, pd.DataFrame(rows), pd.DataFrame(gaps), pd.DataFrame(mech), inter, mit, df

res = {w: run(fp, hh, w) for w, fp, hh in [("2014 (IFLS-5)", F14, "hhid14"), ("2007 (IFLS-4)", F07, "hhid07")]}
OV = pd.DataFrame([res[w][0] for w in res]).set_index("Wave").T
GR = pd.concat([res[w][1] for w in res]); GP = pd.concat([res[w][2] for w in res])
ME = pd.concat([res[w][3] for w in res]); IN = pd.DataFrame([res[w][4] for w in res]); MI = pd.DataFrame([res[w][5] for w in res]).set_index("Wave").T
side = GR.pivot_table(index=["Attribute", "Group"], columns="Wave", values="FNR (%)").round(1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("=== Overall ===\n", OV.to_string())
print("\n=== FNR by group (side by side) ===\n", side.to_string())
print("\n=== FNR gaps ===\n", GP.round(3).to_string(index=False))
print("\n=== Mechanism ===\n", ME.round(2).to_string(index=False))
print("\n=== BMI x male interaction ===\n", IN.round(3).to_string(index=False))
print("\n=== Mitigation E1 ===\n", MI.round(2).to_string())

# --- perubahan dalam-individu (orang yang ada di kedua gelombang) ---
d14, d07 = res["2014 (IFLS-5)"][6], res["2007 (IFLS-4)"][6]
mm = d07.merge(d14, on="pidlink", suffixes=("_07", "_14"))
cat = lambda b: pd.cut(b, [0, 23, 25, 200], labels=["<23", "23–24.9", "≥25"])
chg = {"Persons in both waves": len(mm),
       "Share of 2014 sample also in 2007 (%)": len(mm) / len(d14) * 100,
       "Changed BMI category (%)": (cat(mm.bmi_07).astype(str) != cat(mm.bmi_14).astype(str)).mean() * 100,
       "Mean BMI change (kg/m2)": (mm.bmi_14 - mm.bmi_07).mean(),
       "Changed urban/rural (%)": (mm.urban_07 != mm.urban_14).mean() * 100,
       "Changed current-smoking status (%)": ((mm.smoke_status_07 == 2) != (mm.smoke_status_14 == 2)).mean() * 100,
       "Changed self-rated health poor/good (%)": (mm.srh_poor_07 != mm.srh_poor_14).mean() * 100,
       "Changed CRP status (%)": (mm.crp_high_07 != mm.crp_high_14).mean() * 100,
       "CRP high in 2014 among CRP high in 2007 (%)": mm.crp_high_14[mm.crp_high_07 == 1].mean() * 100}
CH = pd.Series(chg).round(1)
print("\n=== Within-person change ===\n", CH.to_string())

# --- gambar berdampingan ---
order = [("Sex", "Female"), ("Sex", "Male"), ("Age group", "15–39"), ("Age group", "40–59"), ("Age group", "≥60"),
         ("Residence", "Urban"), ("Residence", "Rural"), ("Expenditure", "Richest 40%"), ("Expenditure", "Middle 20%"),
         ("Expenditure", "Poorest 40%"), ("Region", "Java"), ("Region", "Sumatra"), ("Region", "Bali–Nusa Tenggara"),
         ("Region", "Kalimantan"), ("Region", "Sulawesi")]
fig, ax = plt.subplots(figsize=(6.6, 5.6)); yy = np.arange(len(order))[::-1]
for k, (w, col, off) in enumerate([("2007 (IFLS-4)", "#9db7d1", -0.17), ("2014 (IFLS-5)", "#1f4e79", 0.17)]):
    sub = GR[GR.Wave == w].set_index(["Attribute", "Group"])
    v = [sub.loc[o, "FNR (%)"] for o in order]
    lo = [float(sub.loc[o, "FNR 95% CI"].split("–")[0]) for o in order]
    hi = [float(sub.loc[o, "FNR 95% CI"].split("–")[1]) for o in order]
    ax.errorbar(v, yy + off, xerr=[np.array(v) - lo, np.array(hi) - v], fmt="o", ms=4, color=col, ecolor=col, capsize=2, label=w)
ax.set_yticks(yy); ax.set_yticklabels([f"{a}: {b}" for a, b in order], fontsize=7)
ax.set_xlabel("Adults with elevated hs-CRP missed by the rule (%)"); ax.legend(fontsize=7, loc="upper right")
ax.set_title("Missed cases by group, two IFLS waves (threshold 0.155)", fontsize=9); plt.tight_layout()
for ext in ["png", "tiff"]: plt.savefig(os.path.join(OUT, f"fig_fnr_2007_vs_2014.{ext}"), dpi=300)

with pd.ExcelWriter(os.path.join(OUT, "audit_2007_vs_2014.xlsx")) as w:
    OV.to_excel(w, sheet_name="overall"); side.to_excel(w, sheet_name="FNR_side_by_side")
    GR.to_excel(w, sheet_name="per_group", index=False); GP.to_excel(w, sheet_name="FNR_gaps", index=False)
    ME.to_excel(w, sheet_name="mechanism", index=False); IN.to_excel(w, sheet_name="BMI_x_male", index=False)
    MI.to_excel(w, sheet_name="mitigation_E1"); CH.to_frame("value").to_excel(w, sheet_name="within_person_change")
print("saved", OUT)
