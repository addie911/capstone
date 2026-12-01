# Northfield University — Student Success & Retention Platform
**AML001 Capstone Report**  
**Prepared by:** Aditya Devgan  
**Roll No:** 2601060021  
**Date:** 2026-12-01  
**Project:** northfield-student-success  
**Institution:** Northfield University

## 1. Problem Statement
Northfield University's Office of Student Success needs an AI-ready decision-support platform to identify students at risk of adverse term outcomes early enough for intervention. The platform covers acquisition, cleaning, validation, EDA, feature engineering, modeling, evaluation, dashboarding, and reproducible delivery. The capstone uses a deterministic, seeded university dataset for reproducible analysis and evaluation.

## 2. Data Design & Acquisition
- **Domain:** Campus student success analytics, ~3,060 students across 4 terms (2024-Fall–2026-Spring).
- **Target:** `at_risk` (imbalanced, ~17.8% positive), deterministic latent-liability risk model with final-exam shock.
- **Source:** Local FastAPI warehouse service serving CSV extracts; REST ingestion with paginated pulls and hashed landing snapshots.
- **Tables:** students, programs, courses, enrolments, assessments, attendance, lms_events, advising_sessions, support_tickets, finance, term_outcomes.
- **Snapshot:** 2026-04-24. **Seed:** 42.

## 3. Data Quality & Cleaning
### Raw quality
- Quality score: **77.88**
- Checks: **N/A pass / N/A warn / N/A fail** (total 161)

### Clean quality
- Quality score: **100.0**
- Checks: **N/A pass / N/A warn / N/A fail** (total 161)

### Cleaning highlights
- 161-check quality engine across completeness, validity, consistency, timeliness, uniqueness, integrity.
- Quarantined rows logged with reasons; deterministic cleaning actions in `artifacts/reports/cleaning_actions.csv`.
- Post-clean timeliness enforced: advising sessions clamped to teaching term window; support tickets clamped to extract window.

## 4. Exploratory Data Analysis
- Reports: `artifacts/reports/eda_report.html`, `artifacts/reports/eda_profile.json`
- Figures: `artifacts/figures/` (target by term, label reasons, GPA, attendance/LMS/finance/advising vs risk, correlation, missingness, program risk, weekly trend).

## 5. Feature Engineering & Leakage Control
- Feature table: **8,439 student-term records x 65 features**, positive rate **17.79%**.
- Census cutoff: week 6 (day 42); post-census/final-derived/current-term outcome features excluded.
- Prior-term history joined from the previous term only (`prior_term_name` mapping) to prevent future leakage.
- Dependency-free resampling candidates (random oversample, SMOTE-like) used for environment compatibility.

## 6. Modeling & Evaluation
**Protocol:** temporal split — train < 2025-Fall, validation 2025-Fall, test 2026-Spring. Threshold selected on validation by F2; single held-out test evaluation.

| Metric | Value |
|---|---:|
| Selected model | random_forest |
| Test term | 2026-Spring |
| Test rows / positives | 2455 / 454 (18.49%) |
| Threshold | 0.25 |
| PR-AUC | 0.9345 |
| ROC-AUC | 0.9689 |
| Brier | 0.0382 |
| Precision | 0.8072 |
| Recall | 0.8855 |
| F2 | 0.8686 |
| Precision@capacity | 0.9867 |
| Recall@capacity | 0.652 |
| Net value@capacity | 297960.0 |
| ROI@capacity | 3.9728 |

## 7. Dashboard & Serving
- Streamlit dashboard: Executive Overview, Cohort Explorer, Risk Watchlist, Model Performance, Data Quality, Feature Explorer.
- FastAPI scoring endpoint `/v1/risk/score` with API-key auth; paginated warehouse source endpoints.

## 8. Testing & Validation
- Pytest suite: **104 passed, 2 warnings** (`python -m pytest tests -q -p no:cacheprovider --no-cov`).
- Covers generator, quality, cleaning, features, metrics, resampling, model, API, EDA, IO, dashboard.

## 9. Reproducibility
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
python -m aurora.cli run-all
python -m aurora.cli dashboard
python -m pytest tests -q -p no:cacheprovider --no-cov
```

## 10. Limitations & Next Steps
- The capstone dataset is for academic assessment; production use requires privacy review, governance, bias audit, and human-in-the-loop policy.
- Monitor calibration and threshold drift by term.
- Add CI, executed notebooks, model card and data dictionary, and public GitHub release.

## Evidence Artifacts
- `artifacts/reports/metrics.json`, `leaderboard.csv`, `slice_performance.csv`, `threshold_analysis.csv`
- `artifacts/reports/quality_report_raw.html`, `quality_report_clean.html`
- `artifacts/reports/eda_report.html`
- `artifacts/figures/*.png`
- `data/sample/*`
