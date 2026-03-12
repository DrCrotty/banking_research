# Step 5 Robustness and Sensitivity Checks (2026-03-09)

## Output Files
- outputs\qa\step5_method_sensitivity.csv
- outputs\qa\step5_outlier_influence.csv
- outputs\qa\step5_variable_set_sensitivity.csv

## Method Sensitivity (Phases 2/5/7)
- Median Spearman rho by domain:
  - phase2_afs: 0.400
  - phase2_banks: 0.669
  - phase5_deposits: 0.649
  - phase7_money_transfer: 0.242

## Outlier Influence
- Median influential observations removed (Cook's D > 4/n): 32.0
- Median R2 delta after refit: 0.0883
- Median coefficient sign stability: 0.875

## Variable-Set Sensitivity
- Median R2 delta (extended - base): 0.0353
- Median adjusted R2 delta (extended - base): 0.0213

## Notes
- Method sensitivity compares method5 to methods1-4 via tract-level rank agreement and top-decile overlap.
- Outlier influence uses base-model Cook's distance threshold 4/n and refits on retained observations.
- Variable-set sensitivity compares base and extended predictor sets within each MSA/domain.
