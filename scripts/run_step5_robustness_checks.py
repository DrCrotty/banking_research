#!/usr/bin/env python3
"""Step 5 robustness and sensitivity checks for phases 2, 5, 6, and 7."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "outputs" / "qa"
MSAS = ["austin_msa", "dfw_msa", "houston_msa", "san_antonio_msa"]

BASE_PREDICTORS = [
    "median_household_income",
    "median_home_value",
    "median_rent",
    "pct_renters",
    "pct_white_alone",
    "pct_black_alone",
    "pct_hispanic_any_race",
    "pct_commute_public_transit",
]

EXTENDED_CANDIDATES = [
    "median_age",
    "pct_other_race_alone",
    "pct_two_or_more_races",
    "pct_income_less_10k",
    "pct_income_10k_15k",
    "pct_income_15k_25k",
    "pct_income_25k_35k",
    "pct_income_100k_150k",
    "pct_income_150k_200k",
    "pct_income_200k_plus",
    "pct_commute_drive_alone",
    "pct_commute_carpool",
    "pct_commute_walk",
    "pct_commute_other",
]


@dataclass
class DomainSpec:
    domain: str
    csv_path: Path
    target_col: str
    method_cols: list[str]


def load_numeric_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in df.columns:
        try:
            df[c] = pd.to_numeric(df[c])
        except Exception:
            continue
    return df


def available_predictors(df: pd.DataFrame, cols: Iterable[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


def fit_ols(df: pd.DataFrame, y_col: str, x_cols: list[str]):
    data = df[[y_col] + x_cols].dropna().copy()
    if len(data) < max(30, len(x_cols) + 10):
        return None
    y = pd.to_numeric(data[y_col], errors="coerce")
    X = data[x_cols].apply(pd.to_numeric, errors="coerce")
    keep = y.notna() & X.notna().all(axis=1)
    y = y[keep]
    X = X.loc[keep]
    if y.nunique(dropna=True) < 2:
        return None
    if len(y) < max(30, len(x_cols) + 10):
        return None
    X = sm.add_constant(X, has_constant="add")
    model = sm.OLS(y, X).fit()
    return model, data.loc[keep].index, y, X


def method_sensitivity_row(msa: str, domain: str, target: str, alt: str, df: pd.DataFrame) -> dict:
    tmp = df[[target, alt]].dropna().copy()
    if tmp.empty:
        return {
            "MSA": msa,
            "Domain": domain,
            "Target_Method": target,
            "Comparison_Method": alt,
            "N": 0,
            "Spearman_Rho": np.nan,
            "Spearman_P": np.nan,
            "Top10_Jaccard": np.nan,
            "Mean_Delta": np.nan,
        }

    if tmp[target].nunique(dropna=True) < 2 or tmp[alt].nunique(dropna=True) < 2:
        rho, pval = (np.nan, np.nan)
    else:
        rho, pval = spearmanr(tmp[target], tmp[alt])
    t_rank = tmp[target].rank(pct=True, method="average")
    a_rank = tmp[alt].rank(pct=True, method="average")
    t_top = set(tmp.index[t_rank >= 0.9])
    a_top = set(tmp.index[a_rank >= 0.9])
    union = len(t_top.union(a_top))
    jaccard = len(t_top.intersection(a_top)) / union if union else np.nan

    return {
        "MSA": msa,
        "Domain": domain,
        "Target_Method": target,
        "Comparison_Method": alt,
        "N": int(len(tmp)),
        "Spearman_Rho": float(rho) if pd.notna(rho) else np.nan,
        "Spearman_P": float(pval) if pd.notna(pval) else np.nan,
        "Top10_Jaccard": float(jaccard) if pd.notna(jaccard) else np.nan,
        "Mean_Delta": float((tmp[target] - tmp[alt]).mean()),
    }


def sign_stability(params_a: pd.Series, params_b: pd.Series, predictors: list[str]) -> float:
    stable = 0
    total = 0
    for p in predictors:
        if p in params_a.index and p in params_b.index:
            sa = np.sign(params_a[p])
            sb = np.sign(params_b[p])
            if sa == 0 or sb == 0:
                continue
            total += 1
            stable += int(sa == sb)
    return stable / total if total else np.nan


def build_domain_specs() -> list[DomainSpec]:
    specs: list[DomainSpec] = []
    for msa in MSAS:
        specs.append(
            DomainSpec(
                domain="phase2_banks",
                csv_path=PROJECT_ROOT / "phase2_outputs" / msa / f"{msa}_banks_accessibility.csv",
                target_col="banks_2sfca_method5",
                method_cols=["banks_count_method1", "banks_count_method2", "banks_count_method3", "banks_count_method4"],
            )
        )
        specs.append(
            DomainSpec(
                domain="phase2_afs",
                csv_path=PROJECT_ROOT / "phase2_outputs" / msa / f"{msa}_afs_accessibility.csv",
                target_col="afs_2sfca_method5",
                method_cols=["afs_count_method1", "afs_count_method2", "afs_count_method3", "afs_count_method4"],
            )
        )
        specs.append(
            DomainSpec(
                domain="phase5_deposits",
                csv_path=PROJECT_ROOT / "phase5_deposits_analysis" / f"{msa}_deposits_analysis.csv",
                target_col="deposits_weighted_method5",
                method_cols=["deposits_sum_method1", "deposits_sum_method2", "deposits_sum_method3", "deposits_sum_method4"],
            )
        )
        specs.append(
            DomainSpec(
                domain="phase6_cash",
                csv_path=PROJECT_ROOT / "phase6_cash_economy_analysis" / f"{msa}_cash_economy_analysis.csv",
                target_col="cash_economy_index",
                method_cols=[],
            )
        )
        specs.append(
            DomainSpec(
                domain="phase7_money_transfer",
                csv_path=PROJECT_ROOT / "phase7_money_transfer_analysis" / f"{msa}_money_transfer_analysis.csv",
                target_col="money_transfer_2sfca_method5",
                method_cols=[
                    "money_transfer_count_method1",
                    "money_transfer_count_method2",
                    "money_transfer_count_method3",
                    "money_transfer_count_method4",
                ],
            )
        )
    return specs


def infer_msa(stem: str) -> str:
    for msa in MSAS:
        if stem.startswith(msa):
            return msa
    return stem


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = build_domain_specs()

    method_rows: list[dict] = []
    outlier_rows: list[dict] = []
    varset_rows: list[dict] = []

    for spec in specs:
        if not spec.csv_path.exists():
            continue

        msa = infer_msa(spec.csv_path.stem)
        df = load_numeric_df(spec.csv_path)

        for m in spec.method_cols:
            if spec.target_col in df.columns and m in df.columns:
                method_rows.append(method_sensitivity_row(msa, spec.domain, spec.target_col, m, df))

        base = available_predictors(df, BASE_PREDICTORS)
        ext = base + [c for c in available_predictors(df, EXTENDED_CANDIDATES) if c not in base]

        if spec.target_col not in df.columns or len(base) < 4:
            continue

        fit_base = fit_ols(df, spec.target_col, base)
        fit_ext = fit_ols(df, spec.target_col, ext)
        if fit_base is None or fit_ext is None:
            continue

        model_base, idx_base, _, _ = fit_base
        model_ext, idx_ext, _, _ = fit_ext

        # Outlier influence: Cook's D threshold on base model.
        cooks_d = model_base.get_influence().cooks_distance[0]
        threshold = 4.0 / max(len(cooks_d), 1)
        keep_mask = cooks_d <= threshold
        kept_index = idx_base[keep_mask]
        dropped_n = int((~keep_mask).sum())

        refit = None
        if len(kept_index) >= max(30, len(base) + 10):
            refit = fit_ols(df.loc[kept_index], spec.target_col, base)

        if refit is not None:
            model_refit, _, _, _ = refit
            outlier_rows.append(
                {
                    "MSA": msa,
                    "Domain": spec.domain,
                    "Target": spec.target_col,
                    "Base_N": int(model_base.nobs),
                    "CookD_Threshold": threshold,
                    "Influential_N_Removed": dropped_n,
                    "Refit_N": int(model_refit.nobs),
                    "Base_R2": float(model_base.rsquared),
                    "Refit_R2": float(model_refit.rsquared),
                    "R2_Delta": float(model_refit.rsquared - model_base.rsquared),
                    "Sign_Stability": sign_stability(model_base.params, model_refit.params, base),
                }
            )

        varset_rows.append(
            {
                "MSA": msa,
                "Domain": spec.domain,
                "Target": spec.target_col,
                "Base_N": int(model_base.nobs),
                "Extended_N": int(model_ext.nobs),
                "Base_Predictors": len(base),
                "Extended_Predictors": len(ext),
                "Base_R2": float(model_base.rsquared),
                "Extended_R2": float(model_ext.rsquared),
                "R2_Delta_ExtMinusBase": float(model_ext.rsquared - model_base.rsquared),
                "Base_AdjR2": float(model_base.rsquared_adj),
                "Extended_AdjR2": float(model_ext.rsquared_adj),
                "AdjR2_Delta_ExtMinusBase": float(model_ext.rsquared_adj - model_base.rsquared_adj),
            }
        )

    method_df = pd.DataFrame(method_rows)
    outlier_df = pd.DataFrame(outlier_rows)
    varset_df = pd.DataFrame(varset_rows)

    method_path = OUT_DIR / "step5_method_sensitivity.csv"
    outlier_path = OUT_DIR / "step5_outlier_influence.csv"
    varset_path = OUT_DIR / "step5_variable_set_sensitivity.csv"

    method_df.to_csv(method_path, index=False)
    outlier_df.to_csv(outlier_path, index=False)
    varset_df.to_csv(varset_path, index=False)

    # Build compact markdown summary.
    run_date = date.today().isoformat()
    lines: list[str] = []
    lines.append(f"# Step 5 Robustness and Sensitivity Checks ({run_date})")
    lines.append("")
    lines.append("## Output Files")
    lines.append(f"- {method_path.relative_to(PROJECT_ROOT)}")
    lines.append(f"- {outlier_path.relative_to(PROJECT_ROOT)}")
    lines.append(f"- {varset_path.relative_to(PROJECT_ROOT)}")
    lines.append("")

    if not method_df.empty:
        lines.append("## Method Sensitivity (Phases 2/5/7)")
        lines.append(
            "- Median Spearman rho by domain:"
        )
        med = (
            method_df.groupby("Domain", as_index=False)["Spearman_Rho"].median()
            .sort_values("Domain")
        )
        for _, r in med.iterrows():
            lines.append(f"  - {r['Domain']}: {r['Spearman_Rho']:.3f}")
        lines.append("")

    if not outlier_df.empty:
        lines.append("## Outlier Influence")
        lines.append(
            f"- Median influential observations removed (Cook's D > 4/n): {outlier_df['Influential_N_Removed'].median():.1f}"
        )
        lines.append(f"- Median R2 delta after refit: {outlier_df['R2_Delta'].median():.4f}")
        lines.append(f"- Median coefficient sign stability: {outlier_df['Sign_Stability'].median():.3f}")
        lines.append("")

    if not varset_df.empty:
        lines.append("## Variable-Set Sensitivity")
        lines.append(f"- Median R2 delta (extended - base): {varset_df['R2_Delta_ExtMinusBase'].median():.4f}")
        lines.append(f"- Median adjusted R2 delta (extended - base): {varset_df['AdjR2_Delta_ExtMinusBase'].median():.4f}")
        lines.append("")

    lines.append("## Notes")
    lines.append("- Method sensitivity compares method5 to methods1-4 via tract-level rank agreement and top-decile overlap.")
    lines.append("- Outlier influence uses base-model Cook's distance threshold 4/n and refits on retained observations.")
    lines.append("- Variable-set sensitivity compares base and extended predictor sets within each MSA/domain.")

    summary_path = OUT_DIR / f"step5_robustness_summary_{run_date}.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote: {method_path}")
    print(f"Wrote: {outlier_path}")
    print(f"Wrote: {varset_path}")
    print(f"Wrote: {summary_path}")


if __name__ == "__main__":
    main()
