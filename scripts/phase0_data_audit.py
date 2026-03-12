#!/usr/bin/env python3
"""
Phase 0: Input Data Audit and Baseline Cleaning

What this script does:
1. Audits key input files (schema, CRS, geometry validity, duplicates, placeholders)
2. Applies branch deduplication rule:
   remove rows where same bank_name + address appears multiple times and deposits <= 0
3. Writes cleaned bank input and audit/diff outputs for reproducibility
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd

PLACEHOLDER_VALUES = [
    -666666666.66,
    -999999999,
    -888888888,
    -555555555,
    -333333333,
    -222222222,
]


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8-sig") as f:
        # JSON is valid YAML. This keeps config parsing dependency-free.
        return json.load(f)


def resolve_path(project_root: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (project_root / p)

def resolve_project_root(config_path: Path, cfg: Dict[str, Any]) -> Path:
    raw_root = cfg.get("project_root", ".")
    first_try = resolve_path(config_path.parent, raw_root).resolve()
    if (first_try / "scripts").exists() and (first_try / "inputs").exists():
        return first_try

    second_try = resolve_path(config_path.parent.parent, raw_root).resolve()
    if (second_try / "scripts").exists() and (second_try / "inputs").exists():
        return second_try

    return first_try


def safe_float_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def summarize_gdf(name: str, gdf: gpd.GeoDataFrame) -> Dict[str, Any]:
    numeric_cols = gdf.select_dtypes(include=[np.number]).columns.tolist()

    placeholder_counts: Dict[str, int] = {}
    if numeric_cols:
        for col in numeric_cols:
            s = safe_float_series(gdf[col])
            count = int(np.isin(s.fillna(np.nan), PLACEHOLDER_VALUES).sum())
            if count > 0:
                placeholder_counts[col] = count

    summary = {
        "dataset": name,
        "rows": int(len(gdf)),
        "columns": int(len(gdf.columns)),
        "crs": str(gdf.crs),
        "null_geometries": int(gdf.geometry.isnull().sum()),
        "invalid_geometries": int((~gdf.geometry.is_valid).sum()),
        "duplicate_rows": int(gdf.drop(columns=["geometry"], errors="ignore").duplicated().sum()),
        "numeric_columns": len(numeric_cols),
        "placeholder_value_counts": placeholder_counts,
    }
    return summary


def _format_status(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def _build_check(check: str, passed: bool, details: str, severity: str = "error") -> Dict[str, Any]:
    return {
        "check": check,
        "status": _format_status(passed),
        "passed": bool(passed),
        "severity": severity,
        "details": details,
    }


def run_census_schema_checks(
    tracts_gdf: gpd.GeoDataFrame, blockgroups_gdf: gpd.GeoDataFrame
) -> Dict[str, Any]:
    """
    Panel-readiness schema checks for census tract/blockgroup inputs.
    """
    checks: List[Dict[str, Any]] = []

    required_cols = ["GEOID", "year"]
    for dataset_name, gdf in [("census_tracts", tracts_gdf), ("census_blockgroups", blockgroups_gdf)]:
        missing = [c for c in required_cols if c not in gdf.columns]
        checks.append(
            _build_check(
                check=f"{dataset_name}:required_columns",
                passed=len(missing) == 0,
                details=f"Missing columns: {missing}" if missing else "All required columns present.",
            )
        )

    tract_geoid = tracts_gdf["GEOID"].astype(str).str.strip() if "GEOID" in tracts_gdf.columns else pd.Series(dtype=str)
    bg_geoid = (
        blockgroups_gdf["GEOID"].astype(str).str.strip() if "GEOID" in blockgroups_gdf.columns else pd.Series(dtype=str)
    )

    tract_digit_ok = tract_geoid.str.fullmatch(r"\d{11}").fillna(False) if len(tract_geoid) else pd.Series(dtype=bool)
    bg_digit_ok = bg_geoid.str.fullmatch(r"\d{12}").fillna(False) if len(bg_geoid) else pd.Series(dtype=bool)

    checks.append(
        _build_check(
            check="census_tracts:geoid_format",
            passed=bool(len(tract_geoid) > 0 and tract_digit_ok.all()),
            details=f"Invalid tract GEOID rows: {int((~tract_digit_ok).sum())}" if len(tract_geoid) else "GEOID missing.",
        )
    )
    checks.append(
        _build_check(
            check="census_blockgroups:geoid_format",
            passed=bool(len(bg_geoid) > 0 and bg_digit_ok.all()),
            details=f"Invalid blockgroup GEOID rows: {int((~bg_digit_ok).sum())}" if len(bg_geoid) else "GEOID missing.",
        )
    )

    # Uniqueness checks
    if "GEOID" in tracts_gdf.columns and "year" in tracts_gdf.columns:
        tract_dupes = int(tracts_gdf.duplicated(subset=["GEOID", "year"]).sum())
        checks.append(
            _build_check(
                check="census_tracts:unique_geoid_year",
                passed=tract_dupes == 0,
                details=f"Duplicate (GEOID, year) rows: {tract_dupes}",
            )
        )
    if "GEOID" in blockgroups_gdf.columns and "year" in blockgroups_gdf.columns:
        bg_dupes = int(blockgroups_gdf.duplicated(subset=["GEOID", "year"]).sum())
        checks.append(
            _build_check(
                check="census_blockgroups:unique_geoid_year",
                passed=bg_dupes == 0,
                details=f"Duplicate (GEOID, year) rows: {bg_dupes}",
            )
        )

    # Year checks
    for dataset_name, gdf in [("census_tracts", tracts_gdf), ("census_blockgroups", blockgroups_gdf)]:
        if "year" not in gdf.columns:
            checks.append(
                _build_check(
                    check=f"{dataset_name}:year_numeric",
                    passed=False,
                    details="Missing year column.",
                )
            )
            continue

        year_num = pd.to_numeric(gdf["year"], errors="coerce")
        non_numeric = int(year_num.isna().sum())
        checks.append(
            _build_check(
                check=f"{dataset_name}:year_numeric",
                passed=non_numeric == 0,
                details=f"Non-numeric year rows: {non_numeric}",
            )
        )

        if non_numeric < len(gdf):
            min_year = int(year_num.min())
            max_year = int(year_num.max())
            checks.append(
                _build_check(
                    check=f"{dataset_name}:year_reasonable_range",
                    passed=(2000 <= min_year <= 2100) and (2000 <= max_year <= 2100),
                    details=f"Year min/max: {min_year}/{max_year}",
                )
            )

    # Year-set consistency across files
    if "year" in tracts_gdf.columns and "year" in blockgroups_gdf.columns:
        tract_years = set(pd.to_numeric(tracts_gdf["year"], errors="coerce").dropna().astype(int).unique().tolist())
        bg_years = set(pd.to_numeric(blockgroups_gdf["year"], errors="coerce").dropna().astype(int).unique().tolist())
        checks.append(
            _build_check(
                check="census:year_set_consistency",
                passed=tract_years == bg_years,
                details=f"Tract years={sorted(tract_years)}; Blockgroup years={sorted(bg_years)}",
            )
        )

    # Cross-file GEOID hierarchy check: blockgroup GEOID first 11 chars must exist in tract GEOID
    if len(tract_geoid) and len(bg_geoid):
        tract_set = set(tract_geoid.tolist())
        bg_to_tract = bg_geoid.str.slice(0, 11)
        orphan_mask = ~bg_to_tract.isin(tract_set)
        orphan_count = int(orphan_mask.sum())
        checks.append(
            _build_check(
                check="census:blockgroup_parent_tract_exists",
                passed=orphan_count == 0,
                details=f"Blockgroups with missing parent tract GEOID: {orphan_count}",
            )
        )

    total_checks = len(checks)
    failed_checks = sum(1 for c in checks if not c["passed"])

    return {
        "total_checks": total_checks,
        "failed_checks": failed_checks,
        "passed_checks": total_checks - failed_checks,
        "checks": checks,
    }


def dedupe_zero_deposit_duplicates(banks_gdf: gpd.GeoDataFrame) -> Tuple[gpd.GeoDataFrame, pd.DataFrame, Dict[str, int]]:
    df = banks_gdf.copy()

    required = ["bank_name", "address", "deposits"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for dedupe: {missing}")

    df["_bank_name_norm"] = df["bank_name"].astype(str).str.strip().str.lower()
    df["_address_norm"] = df["address"].astype(str).str.strip().str.lower()
    df["_deposits_num"] = pd.to_numeric(df["deposits"], errors="coerce").fillna(0)

    group_sizes = df.groupby(["_bank_name_norm", "_address_norm"], dropna=False).size().rename("group_size")
    df = df.merge(group_sizes, left_on=["_bank_name_norm", "_address_norm"], right_index=True, how="left")

    duplicate_group_mask = df["group_size"] > 1
    zero_dep_mask = df["_deposits_num"] <= 0
    remove_mask = duplicate_group_mask & zero_dep_mask

    removed = df.loc[remove_mask].copy()
    kept = df.loc[~remove_mask].copy()

    helper_cols = ["_bank_name_norm", "_address_norm", "_deposits_num", "group_size"]
    kept = kept.drop(columns=helper_cols, errors="ignore")
    removed = removed.drop(columns=helper_cols, errors="ignore")

    stats = {
        "rows_before": int(len(banks_gdf)),
        "duplicate_group_rows": int(duplicate_group_mask.sum()),
        "rows_removed_zero_deposit_duplicates": int(remove_mask.sum()),
        "rows_after": int(len(kept)),
    }

    return kept, removed, stats


def write_diff_report(qa_dir: Path, stats: Dict[str, int], removed_df: pd.DataFrame) -> None:
    qa_dir.mkdir(parents=True, exist_ok=True)

    diff_rows = [
        {"metric": "rows_before", "value": stats["rows_before"]},
        {"metric": "duplicate_group_rows", "value": stats["duplicate_group_rows"]},
        {"metric": "rows_removed_zero_deposit_duplicates", "value": stats["rows_removed_zero_deposit_duplicates"]},
        {"metric": "rows_after", "value": stats["rows_after"]},
    ]
    pd.DataFrame(diff_rows).to_csv(qa_dir / "banks_baseline_vs_cleaned_diff.csv", index=False)

    keep_cols = [
        "bank_name",
        "address",
        "city",
        "county",
        "zip",
        "branch_id",
        "service_type",
        "deposits",
        "asset_size",
        "geocoded_lat",
        "geocoded_lon",
    ]
    keep_cols = [c for c in keep_cols if c in removed_df.columns]
    removed_df[keep_cols].to_csv(qa_dir / "banks_removed_zero_deposit_duplicates.csv", index=False)


def run_phase0(config_path: Path, write_cleaned: bool) -> Dict[str, Any]:
    cfg = load_config(config_path)
    project_root = resolve_project_root(config_path=config_path, cfg=cfg)

    data_cfg = cfg["data"]
    outputs_cfg = cfg["outputs"]

    qa_dir = resolve_path(project_root, outputs_cfg["qa_dir"])
    qa_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "banks": resolve_path(project_root, data_cfg["banks_file"]),
        "afs": resolve_path(project_root, data_cfg["afs_file"]),
        "money_transfer": resolve_path(project_root, data_cfg["money_transfer_file"]),
        "census_tracts": resolve_path(project_root, data_cfg["census_tracts_file"]),
        "census_blockgroups": resolve_path(project_root, data_cfg["census_blockgroups_file"]),
    }

    audit: Dict[str, Any] = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "config_path": str(config_path.resolve()),
        "dataset_summaries": {},
    }

    loaded: Dict[str, gpd.GeoDataFrame] = {}
    for name, path in datasets.items():
        gdf = gpd.read_file(path)
        loaded[name] = gdf
        audit["dataset_summaries"][name] = summarize_gdf(name, gdf)

    cleaned_banks, removed_rows, dedupe_stats = dedupe_zero_deposit_duplicates(loaded["banks"])
    audit["bank_deduplication"] = dedupe_stats
    audit["census_schema_checks"] = run_census_schema_checks(
        tracts_gdf=loaded["census_tracts"],
        blockgroups_gdf=loaded["census_blockgroups"],
    )

    write_diff_report(qa_dir, dedupe_stats, removed_rows)
    pd.DataFrame(audit["census_schema_checks"]["checks"]).to_csv(
        qa_dir / "census_schema_checks.csv", index=False
    )

    if write_cleaned:
        cleaned_path = resolve_path(project_root, data_cfg["banks_cleaned_file"])
        cleaned_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned_banks.to_file(cleaned_path, driver="GeoJSON")
        audit["cleaned_banks_output"] = str(cleaned_path)

    audit_json = qa_dir / "phase0_data_audit_report.json"
    with audit_json.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    audit_txt = qa_dir / "phase0_data_audit_summary.txt"
    lines: List[str] = [
        "Phase 0 Data Audit Summary",
        "=" * 80,
        f"Run timestamp (UTC): {audit['run_timestamp_utc']}",
        "",
    ]
    for name, summary in audit["dataset_summaries"].items():
        lines.extend(
            [
                f"{name.upper()}",
                "-" * 40,
                f"Rows: {summary['rows']}",
                f"Columns: {summary['columns']}",
                f"CRS: {summary['crs']}",
                f"Null geometries: {summary['null_geometries']}",
                f"Invalid geometries: {summary['invalid_geometries']}",
                f"Duplicate rows (non-geometry): {summary['duplicate_rows']}",
                "",
            ]
        )

    lines.extend(
        [
            "CENSUS SCHEMA CHECKS (PANEL READINESS)",
            "-" * 40,
            f"Total checks: {audit['census_schema_checks']['total_checks']}",
            f"Passed: {audit['census_schema_checks']['passed_checks']}",
            f"Failed: {audit['census_schema_checks']['failed_checks']}",
            f"Detailed checks CSV: {qa_dir / 'census_schema_checks.csv'}",
            "",
            "BANK DEDUPLICATION",
            "-" * 40,
            f"Rows before: {dedupe_stats['rows_before']}",
            f"Rows in duplicate groups: {dedupe_stats['duplicate_group_rows']}",
            f"Rows removed (duplicate group + deposits<=0): {dedupe_stats['rows_removed_zero_deposit_duplicates']}",
            f"Rows after: {dedupe_stats['rows_after']}",
            "",
            f"Diff CSV: {qa_dir / 'banks_baseline_vs_cleaned_diff.csv'}",
            f"Removed rows CSV: {qa_dir / 'banks_removed_zero_deposit_duplicates.csv'}",
            f"JSON report: {audit_json}",
        ]
    )

    audit_txt.write_text("\n".join(lines), encoding="utf-8")

    return audit


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run phase 0 data audit and baseline cleaning.")
    parser.add_argument(
        "--config",
        default="config/project_config.yml",
        help="Path to config file (JSON-formatted YAML).",
    )
    parser.add_argument(
        "--no-write-cleaned",
        action="store_true",
        help="Run audit without writing cleaned bank GeoJSON.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    audit = run_phase0(config_path=config_path, write_cleaned=not args.no_write_cleaned)

    dedupe = audit["bank_deduplication"]
    print("Phase 0 completed.")
    print(f"Rows before: {dedupe['rows_before']}")
    print(f"Rows removed: {dedupe['rows_removed_zero_deposit_duplicates']}")
    print(f"Rows after: {dedupe['rows_after']}")


if __name__ == "__main__":
    main()
