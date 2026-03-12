# Banking Research Project: Consolidated Results Summary (Updated Run)

Date: March 9, 2026
Project root: c:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad\banking_research

## Scope of this summary
This document consolidates the latest completed outputs from Phase 0 through Phase 7 after:
- Input deduplication and schema checks
- Phase 2 rerun on cleaned banks
- Phase 3-7 downstream regeneration
- Environment update to enable full advanced modeling

---

## Phase 0: Data Audit + Cleaning
Source: outputs/qa/phase0_data_audit_summary.txt

Key results:
- Input datasets audited: 5 core datasets + MSA/state boundaries (9 loaded in Phase 1)
- Census schema panel checks: 12/12 PASS
- Bank deduplication rule applied (same bank_name + same address + deposits <= 0):
  - Rows before: 4,394
  - Rows removed: 31
  - Rows after: 4,363
- Cleaned bank file created:
  - data/processed/inputs_clean/traditional_banks_2022_clean_dedup.geojson

QA artifacts:
- outputs/qa/banks_baseline_vs_cleaned_diff.csv
- outputs/qa/banks_removed_zero_deposit_duplicates.csv
- outputs/qa/census_schema_checks.csv
- outputs/qa/phase0_data_audit_report.json

---

## Phase 1: Data Loading/Cleaning Summary
Source: phase1_data_summary.txt

Key results:
- Traditional banks: 4,363 features (cleaned input)
- AFS locations: 1,476
- Census tracts: 6,896
- Census blockgroups: 18,638
- CRS standardized to EPSG:3857
- Placeholder/invalid census values handled; null counts documented in summary file

---

## Phase 2: Spatial Accessibility Measures (Methods 1-5)
Source: phase2_outputs/phase2_summary_report.txt

Latest tract counts by MSA:
- Austin: 520
- DFW: 1,736
- Houston: 1,647
- San Antonio: 527

Method 5 (2SFCA) mean accessibility:
- Banks:
  - Austin 1.76
  - DFW 2.15
  - Houston 1.91
  - San Antonio 1.26
- AFS:
  - Austin 0.30
  - DFW 0.42
  - Houston 0.44
  - San Antonio 0.55

Comparison to previous tracked Phase 2 run:
- Tract rows decreased due to cleaned bank input and refreshed processing
- Most deltas were modest in mean terms; biggest shifts appeared in broad-radius count metrics (especially method4)
- Comparison files:
  - outputs/qa/phase2_old_vs_new_row_summary.csv
  - outputs/qa/phase2_old_vs_new_metric_deltas.csv

---

## Phase 3: Visualization Outputs
Folder: phase3_visualizations

Generated outputs:
- 20 PNG figures total
  - 10 individual choropleths (banks + AFS across methods)
  - 5 bivariate maps
  - 5 odds-ratio maps

---

## Phase 4: Statistical Analysis (Correlations + Regression)
Source: phase4_statistics/phase4_statistical_summary.txt
Environment: statsmodels + scikit-learn installed and used for full run

High-level findings:
- Banks accessibility is repeatedly associated with:
  - pct_pop_25_34 in Austin/DFW
  - transit/public commute patterns in Houston/San Antonio
- AFS accessibility is repeatedly associated with:
  - pct_hispanic_any_race (especially San Antonio/Houston/DFW method3)
  - negative association with pct_white_alone in higher-radius methods

2SFCA regression fit (R-squared) by MSA/service (from summary):
- Austin: Banks 0.460, AFS 0.125
- DFW: Banks 0.479, AFS 0.233
- Houston: Banks 0.513, AFS 0.139
- San Antonio: Banks 0.238, AFS 0.247

Generated outputs include:
- 8 correlation heatmap PNGs
- Correlation CSVs by MSA/service
- regression_summary_all_msas.csv (regenerated)
- comparative_analysis_2sfca.(csv/png)
- phase4_statistical_summary.txt

---

## Phase 5: Deposits Analysis
Source: phase5_deposits_analysis/deposits_analysis_report.txt
Input banks used: cleaned deduped file (4,363 records)

Deposits distribution:
- Mean: $59,163.68
- Median: $18,828.00
- Max: $19,206,215.00
- Zero-deposit branches remaining: 454 (not removed unless duplicate-address rule triggered)

Pattern summary:
- Strongest deposit correlations are generally with transit, home value, per-capita income, and race composition variables
- Young-professional hypothesis (%25-34) is present but not uniformly top-ranked relative to other structural predictors

Outputs:
- 4 MSA CSVs + deposits_analysis_report.txt

---

## Phase 6: Cash Economy Index Analysis
Source: phase6_cash_economy_analysis/cash_economy_analysis_report.txt

Cash Economy Index mean by MSA:
- Austin: 12.31%
- DFW: 14.45%
- Houston: 15.46%
- San Antonio: 14.64%

Key finding:
- Cash economy vs % Hispanic: average correlation 0.490 (moderate covariance confirmed)
- Cash economy -> deposits effect estimated negative in all MSAs; statistically significant in Austin, Houston, San Antonio; not significant in DFW

Outputs:
- 4 MSA CSVs
- cash_economy_analysis_report.txt
- 4 interactive HTML maps

---

## Phase 7: Money Transfer / Remittances Analysis
Source: phase7_money_transfer_analysis/money_transfer_analysis_report.txt

Key finding pattern:
- Strongest consistent correlates of money transfer accessibility:
  - pct_white_alone (negative)
  - pct_hispanic_any_race (positive)
  - median_household_income (negative)
- MSA-specific top correlates vary, but directionality is fairly consistent for race/ethnicity and income structure

Outputs:
- 4 MSA CSVs
- money_transfer_analysis_report.txt
- 4 interactive HTML maps

---

## Output inventory snapshot
- phase3_visualizations: 20 files
- phase4_statistics: 20 files
- phase5_deposits_analysis: 5 files
- phase6_cash_economy_analysis: 9 files
- phase7_money_transfer_analysis: 9 files

---

## Recommended next steps
1. Freeze this run as a reproducible checkpoint.
- Save script/config commit hash and archive outputs/qa + phase2-7 outputs with date tag.

2. Add a single orchestrated runner for Phases 2-7.
- Create one script to run all phases in sequence with consistent `--base-path` and logging.

3. Produce a concise methods/changes appendix.
- Document what changed vs the prior run: dedup rule, tract count shifts, environment/package versions.

4. Build publication-ready tables from generated CSV outputs.
- Table A: accessibility means/max by MSA and method.
- Table B: top demographic correlates by MSA/service.
- Table C: regression summary (2SFCA focus + robustness methods).

5. Run robustness and sensitivity checks before drafting manuscripts.
- Alternative buffer/travel-time assumptions.
- Outlier influence checks.
- Variable-set sensitivity for Phase 4-7 regressions.

6. Split manuscript pipeline into two products.
- Paper 1: Banks vs AFS accessibility geography (Phases 2-4 core).
- Paper 2: Deposits + cash economy + remittance mechanisms (Phases 5-7 core).
