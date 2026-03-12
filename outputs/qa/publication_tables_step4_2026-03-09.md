# Publication-Ready Tables (Step 4)

Run date: 2026-03-09

## Files
- table_a_accessibility_summary.csv
- table_b_top_correlates_2sfca.csv
- table_c_regression_2sfca_robustness.csv

## Table A (Preview: 2SFCA rows)
| MSA | Service | Method | Accessibility_Column | N_Tracts | Mean | Median | Max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| austin_msa | afs | Method5_2SFCA | afs_2sfca_method5 | 520 | 0.303553 | 0.281266 | 4.466917 |
| austin_msa | banks | Method5_2SFCA | banks_2sfca_method5 | 520 | 1.761645 | 1.827386 | 7.957168 |
| dfw_msa | afs | Method5_2SFCA | afs_2sfca_method5 | 1736 | 0.424704 | 0.437239 | 5.228758 |
| dfw_msa | banks | Method5_2SFCA | banks_2sfca_method5 | 1736 | 2.145301 | 2.22844 | 3.848862 |
| houston_msa | afs | Method5_2SFCA | afs_2sfca_method5 | 1647 | 0.443849 | 0.459211 | 4.805199 |
| houston_msa | banks | Method5_2SFCA | banks_2sfca_method5 | 1647 | 1.907102 | 1.938189 | 3.417581 |
| san_antonio_msa | afs | Method5_2SFCA | afs_2sfca_method5 | 527 | 0.54745 | 0.562155 | 2.449631 |
| san_antonio_msa | banks | Method5_2SFCA | banks_2sfca_method5 | 527 | 1.25834 | 1.239346 | 11.011863 |

## Table B (Preview: top 3 by |corr| per MSA/service)
| MSA | Service | Accessibility_Measure | Predictor | Correlation | Abs_Correlation | Direction |
| --- | --- | --- | --- | --- | --- | --- |
| austin_msa | afs | afs_2sfca_method5 | median_household_income | -0.190721 | 0.190721 | negative |
| austin_msa | afs | afs_2sfca_method5 | housing_density_per_sq_mile | 0.156261 | 0.156261 | positive |
| austin_msa | afs | afs_2sfca_method5 | pop_density_per_sq_mile | 0.155796 | 0.155796 | positive |
| austin_msa | banks | banks_2sfca_method5 | pct_pop_25_34 | 0.372654 | 0.372654 | positive |
| austin_msa | banks | banks_2sfca_method5 | pct_pop_under_18 | -0.317704 | 0.317704 | negative |
| austin_msa | banks | banks_2sfca_method5 | per_capita_income | 0.311567 | 0.311567 | positive |
| dfw_msa | afs | afs_2sfca_method5 | median_household_income | -0.291154 | 0.291154 | negative |
| dfw_msa | afs | afs_2sfca_method5 | housing_density_per_sq_mile | 0.28254 | 0.28254 | positive |
| dfw_msa | afs | afs_2sfca_method5 | pop_density_per_sq_mile | 0.272861 | 0.272861 | positive |
| dfw_msa | banks | banks_2sfca_method5 | pct_pop_25_34 | 0.302826 | 0.302826 | positive |
| dfw_msa | banks | banks_2sfca_method5 | pct_pop_under_18 | -0.293733 | 0.293733 | negative |
| dfw_msa | banks | banks_2sfca_method5 | pct_commute_public_transit | 0.281113 | 0.281113 | positive |
| houston_msa | afs | afs_2sfca_method5 | pct_low_income | 0.211062 | 0.211062 | positive |
| houston_msa | afs | afs_2sfca_method5 | median_household_income | -0.206707 | 0.206707 | negative |
| houston_msa | afs | afs_2sfca_method5 | pct_hispanic_any_race | 0.203741 | 0.203741 | positive |
| houston_msa | banks | banks_2sfca_method5 | pct_commute_public_transit | 0.337013 | 0.337013 | positive |
| houston_msa | banks | banks_2sfca_method5 | pct_pop_35_44 | 0.299127 | 0.299127 | positive |
| houston_msa | banks | banks_2sfca_method5 | pct_white_alone | -0.284937 | 0.284937 | negative |
| san_antonio_msa | afs | afs_2sfca_method5 | pct_hispanic_any_race | 0.37265 | 0.37265 | positive |
| san_antonio_msa | afs | afs_2sfca_method5 | median_household_income | -0.34143 | 0.34143 | negative |
| san_antonio_msa | afs | afs_2sfca_method5 | pct_two_or_more_races | 0.324585 | 0.324585 | positive |
| san_antonio_msa | banks | banks_2sfca_method5 | pct_commute_public_transit | 0.269204 | 0.269204 | positive |
| san_antonio_msa | banks | banks_2sfca_method5 | pct_low_income | 0.214751 | 0.214751 | positive |
| san_antonio_msa | banks | banks_2sfca_method5 | median_household_income | -0.212457 | 0.212457 | negative |

## Table C (Full)
| MSA | Service | Focus_Measure | Focus_R2 | Focus_AdjR2 | Focus_F_Statistic | Focus_F_P_Value | Focus_Num_Significant_Vars | Robustness_Methods_N | Robustness_R2_Mean | Robustness_R2_Min | Robustness_R2_Max | Robustness_AdjR2_Mean | Robustness_SigVars_Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| austin_msa | afs | afs_2sfca_method5 | 0.1251518419803573 | 0.0790138052490982 | 2.7125523937945437 | 1.5250866211154218e-05 | 6 | 4 | 0.27690134595632376 | 0.0787298828933502 | 0.4834736117724236 | 0.2387663256619311 | 8.25 |
| austin_msa | banks | banks_2sfca_method5 | 0.4599401373897873 | 0.4314582785097355 | 16.148529466660676 | 1.5180595945171753e-50 | 12 | 4 | 0.43083493479860663 | 0.1915182236861096 | 0.6452365174904835 | 0.40081811594417205 | 9.5 |
| dfw_msa | afs | afs_2sfca_method5 | 0.232854235350298 | 0.2211832055779796 | 19.95147299706025 | 3.920035101376983e-80 | 7 | 4 | 0.2369717681961988 | 0.0390202914730499 | 0.4884115270285032 | 0.22536338081942953 | 8.75 |
| dfw_msa | banks | banks_2sfca_method5 | 0.4785601006553643 | 0.4706271355395303 | 60.325501709337225 | 1.1392432007501403e-219 | 18 | 4 | 0.33274845409044224 | 0.1014912267745357 | 0.5395904218074522 | 0.3225971725259902 | 11.75 |
| houston_msa | afs | afs_2sfca_method5 | 0.1394883663090951 | 0.125137647279043 | 9.71995661102343 | 5.011319318902799e-37 | 8 | 4 | 0.28586365129081914 | 0.0387059715858584 | 0.57298948397469 | 0.27395402719251916 | 10.75 |
| houston_msa | banks | banks_2sfca_method5 | 0.5128821418379467 | 0.5047584962725511 | 63.13448041390172 | 4.85275769834605e-230 | 25 | 4 | 0.36766362989140794 | 0.1056762648203744 | 0.5881814239875114 | 0.3571181808531547 | 16.25 |
| san_antonio_msa | afs | afs_2sfca_method5 | 0.2470481507684757 | 0.2078946546084364 | 6.309734123325042 | 1.587650311742528e-18 | 3 | 4 | 0.34049139313989607 | 0.1091694752156678 | 0.6004698259635193 | 0.3061969455831707 | 7.5 |
| san_antonio_msa | banks | banks_2sfca_method5 | 0.2382059135309197 | 0.1985926210345274 | 6.013282373653102 | 1.914023803288522e-17 | 6 | 4 | 0.3852628469423775 | 0.2270772567214806 | 0.5617393605011854 | 0.3532965149833811 | 10.25 |

## Notes
- Table B uses correlations with `*_2sfca_method5` to maintain comparability across services/MSAs.
- Robustness summary in Table C aggregates methods 1-4 for each MSA/service.
