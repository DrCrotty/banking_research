# Banking Research Project: Consolidated Results Summary (Updated Run)

Date: March 9, 2026
Project root: c:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad\banking_research

## Scope of this summary
This document consolidates the latest completed outputs from Phase 0 through Phase 7 after:
- Input deduplication and schema checks
- Phase 2 rerun on cleaned banks
- Phase 3-7 downstream regeneration
- Environment update to enable full advanced modeling
- Post-run QA fixes and reruns for Phases 5-7 (March 9, 2026)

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

Post-fix method note:
- `deposits_weighted_method5` was corrected and rerun after identifying a CRS mismatch in Method 5 distance calculations.
- Phase 5 exports now include `GEOID` for downstream key-based merges.

Deposits distribution:
- Mean: $59,163.68
- Median: $18,828.00
- Max: $19,206,215.00
- Zero-deposit branches remaining: 454 (not removed unless duplicate-address rule triggered)

`deposits_weighted_method5` (updated) summary by MSA:
- Austin: mean 688,042.52; median 533,328.79; max 3,821,949.00; zero tracts 10
- DFW: mean 2,235,878.56; median 1,762,322.78; max 27,152,312.79; zero tracts 12
- Houston: mean 2,031,268.68; median 1,374,363.11; max 18,319,161.51; zero tracts 17
- San Antonio: mean 679,462.31; median 638,715.33; max 3,842,213.74; zero tracts 22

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
- Phase 6 rerun completed after Phase 5 fix; exports now include `GEOID` for key-based downstream joins.

Outputs:
- 4 MSA CSVs
- cash_economy_analysis_report.txt
- 4 interactive HTML maps

---

## Phase 7: Money Transfer / Remittances Analysis
Source: phase7_money_transfer_analysis/money_transfer_analysis_report.txt

Post-fix workflow note:
- Phase 7 was patched to load and merge Phase 5 deposits + Phase 6 cash-economy outputs by normalized `GEOID`.
- Phase 7 exports now include `GEOID`.

Key finding pattern:
- Strongest consistent correlates of money transfer accessibility:
  - deposits_sum_method3 (positive, strongest in all MSAs after merge fix)
  - pct_white_alone (negative)
  - pct_hispanic_any_race (positive)
  - median_household_income (negative)
- MSA-specific top correlates vary, but directionality is fairly consistent for race/ethnicity and income structure

Remittances hypothesis test (updated run):
- Money transfer -> deposits effect is positive and significant in all 4 MSAs.
- Conclusion in report: does not support the remittances hypothesis.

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

## Step 5 Robustness Checks (Refreshed After Phase 5-7 Fixes)
Source: outputs/qa/step5_robustness_summary_2026-03-09.md

Method sensitivity median Spearman rho by domain:
- phase2_afs: 0.400
- phase2_banks: 0.669
- phase5_deposits: 0.649
- phase7_money_transfer: 0.242

Outlier influence (Cook's D > 4/n):
- Median influential observations removed: 32.0
- Median R-squared delta after refit: 0.0883
- Median coefficient sign stability: 0.875

Variable-set sensitivity (extended vs base):
- Median R-squared delta: 0.0353
- Median adjusted R-squared delta: 0.0213

---

## Recommended next steps
1. Re-freeze reproducible checkpoint (REQUIRED REDO).
- Rationale: prior checkpoint predates the Phase 5 Method 5 fix and the Phase 5-7 `GEOID` integration.
- Action: archive refreshed `phase5_deposits_analysis`, `phase6_cash_economy_analysis`, `phase7_money_transfer_analysis`, and updated `outputs/qa` artifacts (including Step 5 rerun outputs and updated summary/docs).

2. Keep orchestrated runner as canonical execution entrypoint (COMPLETE; STILL VALID).
- `scripts/run_pipeline.py` remains correct; no redesign needed.
- Current validation status: successfully rerun `phase5 phase6 phase7` after fixes.

3. Refresh methods appendix with post-fix details (MINOR UPDATE REMAINING).
- Add explicit note that `deposits_weighted_method5` was corrected due to CRS mismatch and that Phase 7 now merges Phase 5/6 by normalized `GEOID`.

4. Publication-ready tables from Phase 2/4 outputs (COMPLETE; NO REBUILD REQUIRED unless Phase 2/4 reruns).
- Table A: accessibility means/max by MSA and method.
- Table B: top demographic correlates by MSA/service.
- Table C: regression summary (2SFCA focus + robustness methods).

5. Robustness/sensitivity suite (BASELINE COMPLETE; ADVANCED EXTENSIONS REMAIN).
- Completed: method sensitivity, outlier influence, variable-set sensitivity with refreshed post-fix outputs.
- Remaining: alternative buffer/travel-time scenarios and additional outlier/feature-set stress tests for manuscript robustness.

6. Split manuscript pipeline into two products (NEXT MAJOR TASK).
- Paper 1: Banks vs AFS accessibility geography (Phases 2-4 core).
- Paper 2: Deposits + cash economy + remittance mechanisms (Phases 5-7 core).
