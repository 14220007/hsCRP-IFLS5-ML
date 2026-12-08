# Explainable Machine Learning for Elevated hs-CRP in Indonesian Adults (IFLS-5)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23239973.svg)](https://doi.org/10.5281/zenodo.23239973)

Code for the study *"Explainable machine learning for predicting elevated high-sensitivity C-reactive protein in Indonesian adults: Evidence from the Indonesia Family Life Survey"*.

The study predicts elevated hs-CRP (≥3 mg/L) in 5,980 adults from IFLS-5 (2014–15). It compares logistic regression, random forest, XGBoost, LightGBM, two neural networks (a scikit-learn multilayer perceptron and a PyTorch deep neural network), a soft-voting ensemble, and two parsimonious logistic models (BMI only; BMI, sex, age, self-rated health and residence). Models are explained with SHAP.

## Data availability

IFLS data are distributed by RAND Corporation to registered users only, and the IFLS terms of use do not allow redistribution. **This repository contains code and aggregated results only, no IFLS data.** NHANES data used for external validation are public and are downloaded by the notebook from the CDC website. To reproduce the analysis:

1. Register and download from RAND (https://www.rand.org/well-being/social-and-behavioral-policy/data/FLS/IFLS.html):
   - `hh14_all_dta.zip` (IFLS-5 household survey)
   - `hh14_dbs_dta.zip` (IFLS-5 dried blood spot data)
2. Extract both archives into `data/raw/`.
3. Run, from the repository root:

```bash
pip install -r requirements.txt
python src/pce14.py data/raw data/pce14.csv                                   # per capita expenditure
python src/build14.py data/raw data/pce14.csv data/ifls5_analytic.csv          # individual analytic file
python src/make_model_dataset.py data/ifls5_analytic.csv data/crp_ifls5_model.csv
```

Then run the notebooks in this order (Run All in each; edit the `ROOT` path in the first cell):

1. `notebooks/model_crp_ifls5.ipynb`
2. `notebooks/analisis_tambahan.ipynb`
3. `notebooks/analisis_model_sederhana.ipynb`
4. `notebooks/rumus_model_lima_butir.ipynb` (scoring formula of the five-item screening module; runs in 1–2 minutes)
5. `notebooks/analisis_revisi_jurnal4.ipynb` (calibration, decision curve analysis, subgroup performance, leave-one-item-out, alternative outcome, survey-weighted evaluation and geographic internal–external validation; about 15 minutes)
6. `notebooks/validasi_eksternal_nhanes.ipynb` (external validation of the five-item module in NHANES 2017–March 2020; downloads the public NHANES files automatically)

## Version 2.0.0: two-wave equity audit (IFLS-4 2007 and IFLS-5 2014)

Code for the manuscript *"Missed twice by the same rule: men, rural and poorer adults overlooked by a body-mass-based triage rule for C-reactive protein testing in two Indonesian national surveys"*. The same five-item rule (BMI, sex, age, self-rated health, urban residence) is fitted and audited separately in IFLS-4 (2007–2008) and IFLS-5 (2014–2015), with identical code.

Additional data to download from RAND (registered users only; not included here):
- IFLS-4: `hh07_all_dta.zip` (household survey) and `crp_dta.zip` (contains `crp4_public_use_v2017.dta`, CRP on the wave-5 plasma-equivalent scale)

Steps (after building `data/crp_ifls5_model.csv` as above):

```bash
python src/build07.py data/raw07 data/raw07/crp4_public_use_v2017.dta data/crp_ifls4_model.csv      # IFLS-4 analytic sample (n = 7,261)
python src/audit_two_waves.py data/crp_ifls5_model.csv data/crp_ifls4_model.csv results/two_waves     # audit at threshold 0.155 (archived as results/audit_2007_vs_2014_thr0155.xlsx)
THR=0.125 python src/audit_two_waves.py data/crp_ifls5_model.csv data/crp_ifls4_model.csv results/two_waves_thr0125   # archived as results/audit_2007_vs_2014_thr0125.xlsx
python src/extra_stats.py data/crp_ifls5_model.csv data/crp_ifls4_model.csv                            # BMI x male interaction, bootstrap CIs
python src/wave_diff.py data/crp_ifls5_model.csv data/crp_ifls4_model.csv                              # between-wave differences in gaps
```

| Path | Content |
| --- | --- |
| `src/build07.py` | IFLS-4 analytic file and model dataset, ported from `pce14.py`, `build14.py` and `make_model_dataset.py` |
| `src/audit_two_waves.py` | Household-grouped CV with within-fold Platt scaling, false negative rates by group, gaps with household bootstrap CIs, mechanism, strategy E1 and within-person change, for both waves |
| `src/extra_stats.py` | Standardised BMI × male interaction with household bootstrap CIs |
| `src/wave_diff.py` | Between-wave differences in the sex, residence and expenditure gaps |
| `src/make_supp.py` | Builds Supporting Information Tables S1–S8 |
| `results/audit_2007_vs_2014_thr0155.xlsx`, `results/audit_2007_vs_2014_thr0125.xlsx`, `results/fig_fnr_2007_vs_2014.png`, `results/log_thr0155.txt`, `results/log_thr0125.txt` | Aggregated two-wave results at thresholds 0.155 (main) and 0.125, figure and logs (no individual-level data) |

## Repository structure (version 1)

| Path | Content |
| --- | --- |
| `src/pce14.py` | Household per capita expenditure from Book 1 (KS) and Book 2 (KR), following the official IFLS East 2012 PCE do-file |
| `src/build14.py` | Individual-level analytic file (demographics, lifestyle, anthropometry, chronic disease, CES-D, DBS biomarkers) |
| `src/make_model_dataset.py` | Analytic sample: DBS subsample, age ≥15, not pregnant, hs-CRP ≤10 mg/L, complete core predictors (n = 5,980) |
| `notebooks/model_crp_ifls5.ipynb` | Descriptive statistics, logistic regression, tuning with 5-fold CV, test-set evaluation with bootstrap CIs, sensitivity at fixed specificity, SHAP, sex-stratified and sensitivity analyses |
| `notebooks/analisis_tambahan.ipynb` | Repeated cross-validation (individual and household-grouped folds), cluster-robust logistic regression, recalibration, further sensitivity analyses |
| `notebooks/analisis_model_sederhana.ipynb` | BMI-only and five-item logistic models compared with the ensemble and XGBoost |
| `notebooks/rumus_model_lima_butir.ipynb` | Five-item screening module: coefficients on the original scale, Platt recalibration, referral threshold, test-set check and spreadsheet formulas (`results/rumus_model_lima_butir.xlsx`) |
| `notebooks/analisis_revisi_jurnal4.ipynb` | Calibrated out-of-fold predictions (household-grouped CV with within-fold Platt recalibration), calibration, decision curve analysis, confusion matrix at the referral threshold, subgroup performance with household bootstrap CIs, leave-one-item-out, hs-CRP ≥2 mg/L outcome, survey-weighted evaluation, leave-one-region-out validation (`results/analisis_revisi_jurnal4.xlsx`, `results/analisis_revisi_geografis.xlsx`) |
| `notebooks/validasi_eksternal_nhanes.ipynb` | External validation of the five-item formula, applied without refitting, in NHANES 2017–March 2020 (serum hs-CRP): discrimination, calibration, model updating, subgroups and decision curve (`results/validasi_eksternal_nhanes.xlsx`) |
| `results/Online_Resource_2_Screening_calculator.xlsx` | Spreadsheet calculator of the five-item screening module with its model card |
| `results/` | Aggregated result tables (`.xlsx`) and figures (`fig1`, `fig2`, `fig3`, `figS1`, `figS_calibration_oof`, `figS_dca`, `figS_subgroup`, `figS_external_nhanes`) |
| `Supplementary_material.docx` | Supplementary Tables S1–S5 and Figs. S1–S2 |

Software used for the reported results: Python 3, scikit-learn 1.9.1, XGBoost 2.1.4, LightGBM 4.7.0, SHAP 0.46.0, PyTorch 2.14.1 (CPU). The notebooks print `MODE: FINAL` when all packages are installed.

## Citation

See `CITATION.cff` or cite the archived code: https://doi.org/10.5281/zenodo.23239973. Please also cite the IFLS data: Strauss, J., Witoelar, F., Sikoki, B., & Wattie, A. M. (2009). *The fourth wave of the Indonesia Family Life Survey (IFLS4): Overview and field report* (WR-675/1-NIA/NICHD). RAND; and Strauss, J., Witoelar, F., & Sikoki, B. (2016). *The fifth wave of the Indonesia Family Life Survey: Overview and field report* (WR-1143/1-NIA/NICHD). RAND.

## License

Code: MIT License (see `LICENSE`). IFLS data remain subject to RAND's terms of use.
