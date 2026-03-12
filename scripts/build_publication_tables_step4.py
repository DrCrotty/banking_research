#!/usr/bin/env python3
"""Build publication-ready tables (Step 4) from Phase 2 and Phase 4 outputs."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE2_DIR = PROJECT_ROOT / "phase2_outputs"
PHASE4_DIR = PROJECT_ROOT / "phase4_statistics"
QA_DIR = PROJECT_ROOT / "outputs" / "qa"

MSAS = ["austin_msa", "dfw_msa", "houston_msa", "san_antonio_msa"]
SERVICES = ["banks", "afs"]
METHOD_COLS = {
    "banks": [
        "banks_count_method1",
        "banks_count_method2",
        "banks_count_method3",
        "banks_count_method4",
        "banks_2sfca_method5",
    ],
    "afs": [
        "afs_count_method1",
        "afs_count_method2",
        "afs_count_method3",
        "afs_count_method4",
        "afs_2sfca_method5",
    ],
}


def method_label(col: str) -> str:
    if "method1" in col:
        return "Method1_1mile"
    if "method2" in col:
        return "Method2_2mile"
    if "method3" in col:
        return "Method3_5mile"
    if "method4" in col:
        return "Method4_10mile"
    if "method5" in col:
        return "Method5_2SFCA"
    return col


def build_table_a() -> pd.DataFrame:
    rows: list[dict] = []
    for msa in MSAS:
        for service in SERVICES:
            csv_path = PHASE2_DIR / msa / f"{msa}_{service}_accessibility.csv"
            df = pd.read_csv(csv_path)
            for col in METHOD_COLS[service]:
                series = pd.to_numeric(df[col], errors="coerce")
                rows.append(
                    {
                        "MSA": msa,
                        "Service": service,
                        "Method": method_label(col),
                        "Accessibility_Column": col,
                        "N_Tracts": int(series.notna().sum()),
                        "Mean": round(float(series.mean()), 6),
                        "Median": round(float(series.median()), 6),
                        "Max": round(float(series.max()), 6),
                    }
                )
    out = pd.DataFrame(rows).sort_values(["MSA", "Service", "Method"]).reset_index(drop=True)
    return out


def build_table_b() -> pd.DataFrame:
    rows: list[dict] = []
    for msa in MSAS:
        for service in SERVICES:
            corr_path = PHASE4_DIR / f"correlations_{msa}_{service}.csv"
            df = pd.read_csv(corr_path)

            # Standardize first column name used for predictors.
            predictor_col = df.columns[0]
            df = df.rename(columns={predictor_col: "Predictor"})

            # Focus on 2SFCA correlation for publication-facing comparability.
            measure_col = f"{service}_2sfca_method5"
            if measure_col not in df.columns:
                continue

            # Keep demographic/economic/commute structure variables and densities.
            keep_prefixes = (
                "pct_",
                "median_",
                "mean_",
                "per_capita_",
                "pop_density_",
                "housing_density_",
            )
            work = df[df["Predictor"].astype(str).str.startswith(keep_prefixes)].copy()
            work["Correlation"] = pd.to_numeric(work[measure_col], errors="coerce")
            work = work.dropna(subset=["Correlation"])
            work["Abs_Correlation"] = work["Correlation"].abs()
            top = work.sort_values("Abs_Correlation", ascending=False).head(5)

            for _, r in top.iterrows():
                rows.append(
                    {
                        "MSA": msa,
                        "Service": service,
                        "Accessibility_Measure": measure_col,
                        "Predictor": r["Predictor"],
                        "Correlation": round(float(r["Correlation"]), 6),
                        "Abs_Correlation": round(float(r["Abs_Correlation"]), 6),
                        "Direction": "positive" if float(r["Correlation"]) >= 0 else "negative",
                    }
                )

    out = (
        pd.DataFrame(rows)
        .sort_values(["MSA", "Service", "Abs_Correlation"], ascending=[True, True, False])
        .reset_index(drop=True)
    )
    return out


def build_table_c() -> pd.DataFrame:
    reg = pd.read_csv(PHASE4_DIR / "regression_summary_all_msas.csv")
    reg = reg.copy()

    focus = reg[reg["Accessibility_Measure"].str.contains("2sfca", case=False, na=False)].copy()
    robust = reg[~reg["Accessibility_Measure"].str.contains("2sfca", case=False, na=False)].copy()

    robust_agg = (
        robust.groupby(["MSA", "Service_Type"], as_index=False)
        .agg(
            Robustness_Methods_N=("Accessibility_Measure", "count"),
            Robustness_R2_Mean=("R_Squared", "mean"),
            Robustness_R2_Min=("R_Squared", "min"),
            Robustness_R2_Max=("R_Squared", "max"),
            Robustness_AdjR2_Mean=("Adj_R_Squared", "mean"),
            Robustness_SigVars_Mean=("Num_Significant_Vars", "mean"),
        )
    )

    out = focus.merge(robust_agg, on=["MSA", "Service_Type"], how="left")
    out = out.rename(
        columns={
            "Service_Type": "Service",
            "Accessibility_Measure": "Focus_Measure",
            "R_Squared": "Focus_R2",
            "Adj_R_Squared": "Focus_AdjR2",
            "F_Statistic": "Focus_F_Statistic",
            "F_P_Value": "Focus_F_P_Value",
            "Num_Significant_Vars": "Focus_Num_Significant_Vars",
        }
    )

    numeric_cols = [
        "Focus_R2",
        "Focus_AdjR2",
        "Focus_F_Statistic",
        "Focus_F_P_Value",
        "Focus_Num_Significant_Vars",
        "Robustness_R2_Mean",
        "Robustness_R2_Min",
        "Robustness_R2_Max",
        "Robustness_AdjR2_Mean",
        "Robustness_SigVars_Mean",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.sort_values(["MSA", "Service"]).reset_index(drop=True)
    return out


def build_markdown(table_a: pd.DataFrame, table_b: pd.DataFrame, table_c: pd.DataFrame) -> str:
    def as_md_table(df: pd.DataFrame) -> str:
        if df.empty:
            return "_No rows._"
        header = "| " + " | ".join(df.columns.astype(str)) + " |"
        sep = "| " + " | ".join(["---"] * len(df.columns)) + " |"
        body = []
        for _, row in df.iterrows():
            body.append("| " + " | ".join(str(v) for v in row.values) + " |")
        return "\n".join([header, sep] + body)

    lines: list[str] = []
    lines.append("# Publication-Ready Tables (Step 4)")
    lines.append("")
    lines.append("Run date: 2026-03-09")
    lines.append("")
    lines.append("## Files")
    lines.append("- table_a_accessibility_summary.csv")
    lines.append("- table_b_top_correlates_2sfca.csv")
    lines.append("- table_c_regression_2sfca_robustness.csv")
    lines.append("")

    lines.append("## Table A (Preview: 2SFCA rows)")
    a_preview = table_a[table_a["Method"] == "Method5_2SFCA"].copy()
    lines.append(as_md_table(a_preview))
    lines.append("")

    lines.append("## Table B (Preview: top 3 by |corr| per MSA/service)")
    b_preview = (
        table_b.sort_values(["MSA", "Service", "Abs_Correlation"], ascending=[True, True, False])
        .groupby(["MSA", "Service"], as_index=False)
        .head(3)
        .reset_index(drop=True)
    )
    lines.append(as_md_table(b_preview))
    lines.append("")

    lines.append("## Table C (Full)")
    lines.append(as_md_table(table_c))
    lines.append("")

    lines.append("## Notes")
    lines.append("- Table B uses correlations with `*_2sfca_method5` to maintain comparability across services/MSAs.")
    lines.append("- Robustness summary in Table C aggregates methods 1-4 for each MSA/service.")

    return "\n".join(lines) + "\n"


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)

    table_a = build_table_a()
    table_b = build_table_b()
    table_c = build_table_c()

    table_a_path = QA_DIR / "table_a_accessibility_summary.csv"
    table_b_path = QA_DIR / "table_b_top_correlates_2sfca.csv"
    table_c_path = QA_DIR / "table_c_regression_2sfca_robustness.csv"
    md_path = QA_DIR / "publication_tables_step4_2026-03-09.md"

    table_a.to_csv(table_a_path, index=False)
    table_b.to_csv(table_b_path, index=False)
    table_c.to_csv(table_c_path, index=False)
    md_path.write_text(build_markdown(table_a=table_a, table_b=table_b, table_c=table_c), encoding="utf-8")

    print(f"Wrote: {table_a_path}")
    print(f"Wrote: {table_b_path}")
    print(f"Wrote: {table_c_path}")
    print(f"Wrote: {md_path}")


if __name__ == "__main__":
    main()
