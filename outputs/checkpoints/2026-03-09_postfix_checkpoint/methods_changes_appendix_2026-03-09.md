# Methods and Changes Appendix (Run Date: 2026-03-09)

## Purpose
This appendix documents methodological and environment changes relative to the prior tracked run, and summarizes observed output impacts.

## A. Input and Preprocessing Changes

### A1. Bank deduplication rule (new)
- Rule applied in Phase 0: remove duplicate rows where `(bank_name, address)` match and `deposits <= 0`.
- Baseline traditional bank rows: 4,394.
- Rows removed by rule: 31.
- Cleaned rows used downstream: 4,363.
- Cleaned file used in downstream phases:
  - `data/processed/inputs_clean/traditional_banks_2022_clean_dedup.geojson`

### A2. Census schema checks (formalized)
- Census schema checks executed in Phase 0 and recorded before analysis reruns.
- Result: 12/12 checks passed.
- QA evidence:
  - `outputs/qa/census_schema_checks.csv`
  - `outputs/qa/phase0_data_audit_report.json`

## B. Pipeline Execution Changes

### B1. Orchestrated runner for phases 2-7
- Added single-entry pipeline execution path for analysis phases with standardized arguments and per-phase logging.
- Execution command used for this run:
  - `python scripts/run_pipeline.py --config config/project_config.yml --analysis`
- Configured analysis phase order:
  - phase2, phase3, phase4, phase5, phase6, phase7.
- Per-phase run metadata and command records:
  - `outputs/qa/pipeline_run_summary.json`
- Raw logs:
  - `outputs/logs/phase2_20260309_093028.log`
  - `outputs/logs/phase3_20260309_093303.log`
  - `outputs/logs/phase4_20260309_093444.log`
  - `outputs/logs/phase5_20260309_093647.log`
  - `outputs/logs/phase6_20260309_093746.log`
  - `outputs/logs/phase7_20260309_093802.log`

## C. Environment / Dependency Changes

### C1. Added packages required for advanced analysis
- `statsmodels==0.14.6`
- `scikit-learn==1.8.0`

### C2. Runtime environment snapshot for this run
- Python: 3.13.1
- OS: Windows 11 (10.0.22631)
- pandas: 2.2.2
- geopandas: 1.0.1
- numpy: 2.4.2
- scipy: 1.17.1
- statsmodels: 0.14.6
- scikit-learn: 1.8.0

## D. Quantified Output Shifts vs Prior Phase 2 Run

Source comparisons:
- `outputs/qa/phase2_old_vs_new_row_summary.csv`
- `outputs/qa/phase2_old_vs_new_metric_deltas.csv`

### D1. Tract row-count deltas
- Austin: 529 -> 520 (delta -9)
- DFW: 1748 -> 1736 (delta -12)
- Houston: 1652 -> 1647 (delta -5)
- San Antonio: 535 -> 527 (delta -8)

### D2. Metric-level shift pattern
- Methods 1-2 (shorter-radius counts): generally near-zero mean deltas.
- Method 3-4 (larger-radius counts): larger absolute tract-level shifts, with many changed tracts in major metros.
- Method 5 (2SFCA): small net mean shifts, but broad tract-level recalibration (many tracts changed with modest average deltas).

Selected examples (mean delta on overlap tracts):
- Austin banks method4: -2.4346
- DFW banks method4: -2.5063
- Houston banks method4: -3.3169
- Austin banks 2SFCA: +0.0206
- DFW banks 2SFCA: -0.0076
- Houston banks 2SFCA: -0.0162

## E. Reproducibility Notes
- This appendix corresponds to the run captured in:
  - `outputs/qa/pipeline_run_summary.json` (generated 2026-03-09).
- The broader run checkpoint bundle remains archived under:
  - `outputs/checkpoints/2026-03-09_repro_checkpoint/`

## F. Interpretation Guardrails
- Output differences should be attributed to both:
  - input cleaning changes (bank deduplication), and
  - deterministic rerun of all downstream phases under the updated environment.
- No conceptual model redesign was introduced in this step; this appendix documents implementation and data-handling updates only.
