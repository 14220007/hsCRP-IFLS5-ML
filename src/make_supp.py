import sys, docx, pandas as pd
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT
# Usage: python src/make_supp.py <out.docx> <previous_supplement.docx> <results/two_waves folder> <results/two_waves_thr0125 folder>
old = docx.Document(sys.argv[2])
X = pd.read_excel(f"{sys.argv[3]}/audit_2007_vs_2014.xlsx", sheet_name=None)
X125 = pd.read_excel(f"{sys.argv[4]}/audit_2007_vs_2014.xlsx", sheet_name=None)

d = docx.Document()
sec = d.sections[0]; sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"): setattr(sec, m, Cm(2))
st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)

def table(rows, header, caption, note):
    p = d.add_paragraph(); r = p.add_run(caption); r.bold = True
    t = d.add_table(rows=1, cols=len(header)); t.style = "Table Grid"
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = str(h); c.paragraphs[0].runs[0].bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row): cells[i].text = "" if v is None else str(v)
    for row in t.rows:
        for c in row.cells:
            for pp in c.paragraphs:
                for rr in pp.runs: rr.font.size = Pt(8.5)
    if note:
        n = d.add_paragraph(note); n.runs[0].font.size = Pt(8.5); n.runs[0].italic = True
    d.add_paragraph()

def old_table(i):
    t = old.tables[i]
    return [c.text.strip() for c in t.rows[0].cells], [[c.text.strip() for c in r.cells] for r in t.rows[1:]]

h = d.add_heading("Supporting Information", level=1)
d.add_paragraph("Missed twice by the same rule: men, rural and poorer adults overlooked by a body-mass-based triage rule "
                "for C-reactive protein testing in two Indonesian national surveys")
d.add_paragraph("Contents: Table S1 model comparison (2014); Table S2 participant flow; Table S3 participant characteristics; "
                "Table S4 differences in the false negative rate; Table S5 profile of cases; Table S6 sensitivity analyses (2014); "
                "Table S7 audit at a prevalence-matched threshold; Table S8 comparison between waves.")

hd, rows = old_table(0)
table(rows, hd, "Table S1. Development comparison on IFLS-5 (2014–2015): calibrated out-of-fold performance of the five-item rule and comparator models (n = 5,980; 904 cases)",
      "Household-grouped 5-fold cross-validation repeated three times, with Platt recalibration inside each training fold; 95% confidence intervals from household bootstrap resamples. "
      "The ensemble combined random forest, multilayer perceptron and logistic regression. In earlier development on these data, LightGBM and a deep neural network performed no better than XGBoost. "
      "Survey-weighted AUC used the IFLS-5 biomarker weights. AUC-PR, area under the precision–recall curve; O/E, observed-to-expected ratio.")

table([["Adults aged ≥15 years, household members, with hs-CRP", "6,853", "8,001"],
       ["Excluded: pregnant", "100", "124"],
       ["Excluded: hs-CRP >10 mg/L", "240", "195"],
       ["Excluded: missing core predictors", "533 (8.2%)", "421 (5.5%)"],
       ["Analytic sample (households)", "5,980 (3,655)", "7,261 (3,370)"],
       ["Elevated hs-CRP ≥3 mg/L, n (%)", "904 (15.1)", "908 (12.5)"],
       ["Persons in both analytic samples", "4,410 (73.7% of 2014 sample)", "–"]],
      ["Step", "IFLS-5 (2014–2015)", "IFLS-4 (2007–2008)"],
      "Table S2. Participant flow in each wave",
      "Core predictors: age, sex, education, per capita expenditure, smoking status, BMI, systolic blood pressure, walking days; in 2014 also the number of chronic conditions, "
      "which was not required in 2007 because the IFLS-4 chronic-condition module was completed by fewer than half of respondents. Self-rated health and residence were also required.")

table([["Women, %", "53.4", "54.1"], ["Age, years, mean (SD)", "41.2 (18.0)", "41.8 (17.6)"],
       ["BMI, kg/m², mean (SD)", "22.2 (4.2)", "23.0 (4.3)"], ["BMI <23 kg/m², %", "64.4", "55.2"], ["BMI ≥25 kg/m², %", "22.1", "30.1"],
       ["Urban residence, %", "52.3", "57.8"], ["Poor self-rated health, %", "15.5", "22.4"], ["Current smoker, %", "32.8", "31.0"],
       ["hs-CRP, mg/L, median (IQR)", "0.85 (0.56–1.82)", "0.69 (0.25–1.87)"], ["Elevated hs-CRP ≥3 mg/L, %", "12.5", "15.1"]],
      ["Characteristic", "IFLS-4 2007 (n = 7,261)", "IFLS-5 2014 (n = 5,980)"],
      "Table S3. Participant characteristics in each wave (unweighted)",
      "2007 hs-CRP values are wave-5 plasma equivalents published by RAND (1.228 × wave-4 serum equivalent + 0.312); values below the 2007 detection limit were imputed by RAND, "
      "which compresses the lower tail of the 2007 distribution. The binary outcome at 3 mg/L is not affected by the lower tail.")

G = X["FNR_gaps"].copy()
def pfmt(p): return "<0.002" if p < 0.002 else f"{p:.3f}"
rows = []
for comp in G.Comparison.unique():
    a = G[(G.Comparison == comp) & G.Wave.str.startswith("2007")]; b = G[(G.Comparison == comp) & G.Wave.str.startswith("2014")]
    attr = (a if len(a) else b).Attribute.iloc[0]
    f = lambda z: (f"{z['FNR gap (pp)'].iloc[0]:.1f}", z["95% CI"].iloc[0], pfmt(z["p (bootstrap)"].iloc[0])) if len(z) else ("", "", "")
    rows.append([attr, comp, *f(a), *f(b)])
table(rows, ["Attribute", "Group vs reference", "2007 gap (pp)", "2007 95% CI", "2007 p", "2014 gap (pp)", "2014 95% CI", "2014 p"],
      "Table S4. Differences in the false negative rate between each group and its reference group, threshold 0.155",
      "500 household bootstrap resamples; percentile intervals with cross-validated predictions held fixed. Bootstrap p-values have a resolution of 0.002. "
      "With 10 comparisons per wave the Bonferroni threshold is 0.005. pp, percentage points.")

M = X["mechanism"]; F = X["per_group"]
rows = []
for attr, grp in [("Sex", "Female"), ("Sex", "Male"), ("Residence", "Urban"), ("Residence", "Rural"), ("Age group", "15–39"), ("Age group", "40–59"), ("Age group", "≥60")]:
    r = [attr, grp]
    for w in ["2007", "2014"]:
        m = M[(M.Attribute == attr) & (M.Group == grp) & M.Wave.str.startswith(w)].iloc[0]
        fn = F[(F.Attribute == attr) & (F.Group == grp) & F.Wave.str.startswith(w)].iloc[0]
        r += [int(m.Cases), f"{m['Mean BMI in cases']:.1f}", f"{m['Cases with BMI <23 (%)']:.1f}", f"{m['Mean predicted risk in cases']:.3f}", f"{fn['FNR (%)']:.1f}"]
    rows.append(r)
table(rows, ["Attribute", "Group", "2007 cases", "2007 mean BMI", "2007 BMI<23 (%)", "2007 mean risk", "2007 missed (%)",
             "2014 cases", "2014 mean BMI", "2014 BMI<23 (%)", "2014 mean risk", "2014 missed (%)"],
      "Table S5. Profile of adults with elevated hs-CRP (≥3 mg/L), by group and wave",
      "BMI <23 kg/m² is the Asia-Pacific cut-off for overweight. Mean risk is the mean calibrated out-of-fold predicted risk among cases.")

hd, rows = old_table(5)
table(rows, hd, "Table S6. Sensitivity analyses in IFLS-5 (2014–2015): referral threshold, outcome definition and survey weights",
      "The rule was refitted for hs-CRP ≥2 mg/L with the same household-grouped cross-validation and within-fold Platt scaling. Survey-weighted estimates used the IFLS-5 biomarker weights "
      "(pwt14dbsxa) for AUC, sensitivity and false negative rates; prevalence and the share flagged are unweighted. Values in brackets are 95% percentile intervals from 300 household bootstrap resamples. pp, percentage points.")

F125 = X125["per_group"]
rows = []
for attr, grp in [("Sex", "Female"), ("Sex", "Male"), ("Age group", "15–39"), ("Age group", "40–59"), ("Age group", "≥60"), ("Residence", "Urban"), ("Residence", "Rural"),
                  ("Expenditure", "Richest 40%"), ("Expenditure", "Middle 20%"), ("Expenditure", "Poorest 40%"), ("Region", "Java"), ("Region", "Sumatra"),
                  ("Region", "Bali–Nusa Tenggara"), ("Region", "Kalimantan"), ("Region", "Sulawesi")]:
    r = [attr, grp]
    for w in ["2007", "2014"]:
        a = F[(F.Attribute == attr) & (F.Group == grp) & F.Wave.str.startswith(w)].iloc[0]
        b = F125[(F125.Attribute == attr) & (F125.Group == grp) & F125.Wave.str.startswith(w)].iloc[0]
        r += [f"{a['FNR (%)']:.1f}", f"{b['FNR (%)']:.1f} ({b['FNR 95% CI']})"]
    rows.append(r)
table(rows, ["Attribute", "Group", "2007 FNR at 0.155", "2007 FNR at 0.125 (95% CI)", "2014 FNR at 0.155", "2014 FNR at 0.125 (95% CI)"],
      "Table S7. False negative rate (%) by group at the main threshold (0.155) and at a threshold close to the 2007 prevalence (0.125)",
      "Share flagged at 0.125: 37.8% (2007) and 51.1% (2014); overall sensitivity 0.602 and 0.729.")

MI = X["mitigation_E1"].set_index(X["mitigation_E1"].columns[0])
CH = X["within_person_change"].set_index(X["within_person_change"].columns[0])["value"]
rows = [["Between-wave difference in gap (2014 − 2007), men vs women", "19.6 pp (95% CI 10.4 to 29.2)"],
        ["Between-wave difference in gap, rural vs urban", "−3.5 pp (−12.1 to 6.4)"],
        ["Between-wave difference in gap, poorest vs richest", "−5.5 pp (−15.2 to 5.0)"],
        ["Standardised BMI × male interaction, 2007", "−0.19 (95% CI −0.35 to −0.05)"],
        ["Standardised BMI × male interaction, 2014", "−0.19 (95% CI −0.35 to −0.04)"],
        ["E1 (threshold 0.10 for men): FNR men, 2007 / 2014", f"{MI.loc['FNR men, E1 (%)','2007 (IFLS-4)']:.1f}% / {MI.loc['FNR men, E1 (%)','2014 (IFLS-5)']:.1f}%"],
        ["E1: extra tests and extra cases per 1,000 adults, 2007", f"{MI.loc['Extra tests per 1000','2007 (IFLS-4)']:.0f} tests, {MI.loc['Extra cases per 1000','2007 (IFLS-4)']:.1f} cases ({MI.loc['Tests per extra case','2007 (IFLS-4)']:.1f} per case)"],
        ["E1: extra tests and extra cases per 1,000 adults, 2014", f"{MI.loc['Extra tests per 1000','2014 (IFLS-5)']:.0f} tests, {MI.loc['Extra cases per 1000','2014 (IFLS-5)']:.1f} cases ({MI.loc['Tests per extra case','2014 (IFLS-5)']:.1f} per case)"]]
rows += [[f"Within-person change: {k}", f"{v:g}"] for k, v in CH.items()]
table(rows, ["Measure", "Value"], "Table S8. Comparison between waves: change in gaps, mechanism, mitigation and within-person change",
      "Between-wave differences compare independent household bootstrap distributions (500 resamples per wave); because most participants appear in both waves, these tests are approximate. "
      "Interaction coefficients come from a logistic model of hs-CRP ≥3 mg/L on the five standardised predictors plus BMI × male, with 95% CIs from 300 household bootstrap resamples. "
      "Within-person change uses the 4,410 persons present in both analytic samples; BMI categories <23, 23–24.9 and ≥25 kg/m².")
d.save(sys.argv[1]); print("saved")
