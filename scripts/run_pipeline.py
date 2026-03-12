#!/usr/bin/env python3
"""
Pipeline runner for banking_research.

Current default phases:
- phase0: input data audit + branch dedupe + diff report
- phase1: existing phase1 loader/summary with configurable project root
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def resolve_path(base: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (base / p)

def resolve_project_root(config_path: Path, cfg: Dict[str, Any]) -> Path:
    raw_root = cfg.get("project_root", ".")
    first_try = resolve_path(config_path.parent, raw_root).resolve()
    if (first_try / "scripts").exists() and (first_try / "inputs").exists():
        return first_try

    second_try = resolve_path(config_path.parent.parent, raw_root).resolve()
    if (second_try / "scripts").exists() and (second_try / "inputs").exists():
        return second_try

    return first_try


def import_module_from_path(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_phase0(project_root: Path, config_path: Path) -> Dict[str, Any]:
    module = import_module_from_path("phase0_data_audit", project_root / "scripts" / "phase0_data_audit.py")
    return module.run_phase0(config_path=config_path, write_cleaned=True)


def run_phase1(project_root: Path, config_path: Path) -> Dict[str, Any]:
    module = import_module_from_path(
        "phase1_dataloading_cleaning_060325",
        project_root / "scripts" / "phase1_dataloading_cleaning_060325.py",
    )

    loader = module.TexasFinancialDataLoader(
        base_path=str(project_root),
        config_path=str(config_path),
        prefer_cleaned_banks=True,
    )
    data = loader.load_all_data()
    loader.standardize_crs()
    summary = loader.generate_data_summary()

    summary_path = project_root / "phase1_data_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")

    return {
        "datasets_loaded": len(data),
        "summary_path": str(summary_path),
    }


def run_script_phase(
    project_root: Path,
    config_path: Path,
    phase: str,
    logs_dir: Path,
) -> Dict[str, Any]:
    """
    Run phase2-7 scripts as subprocesses with consistent base-path and logging.
    """
    script_map = {
        "phase2": ("phase2_spatial_accessibility_measures_060325.py", ["--base-path", ".", "--config", str(config_path), "--prefer-cleaned-banks"]),
        "phase3": ("phase3_visualizations_accessibility_060325.py", ["--base-path", "."]),
        "phase4": ("phase4_statistical_analysis_access_predictors_060325.py", ["--base-path", "."]),
        "phase5": ("phase5_bank_deposit_neighboghood_analysis_060325.py", ["--base-path", "."]),
        "phase6": ("phase6_cash_economy_index_analysis_060325.py", ["--base-path", "."]),
        "phase7": ("phase7_money_transfer_remittances_analysis_060325.py", ["--base-path", "."]),
    }
    if phase not in script_map:
        raise ValueError(f"Unsupported script phase: {phase}")

    script_name, script_args = script_map[phase]
    script_path = project_root / "scripts" / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found for {phase}: {script_path}")

    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = logs_dir / f"{phase}_{ts}.log"

    cmd = ["python", str(script_path)] + script_args
    started = time.time()
    proc = subprocess.run(
        cmd,
        cwd=project_root,
        capture_output=True,
        text=True,
    )
    duration_sec = round(time.time() - started, 2)

    log_text = []
    log_text.append(f"phase={phase}")
    log_text.append(f"command={' '.join(cmd)}")
    log_text.append(f"return_code={proc.returncode}")
    log_text.append(f"duration_sec={duration_sec}")
    log_text.append("")
    log_text.append("=== STDOUT ===")
    log_text.append(proc.stdout or "")
    log_text.append("")
    log_text.append("=== STDERR ===")
    log_text.append(proc.stderr or "")
    log_file.write_text("\n".join(log_text), encoding="utf-8")

    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").splitlines()[-20:]
        raise RuntimeError(
            f"{phase} failed with code {proc.returncode}. "
            f"See log: {log_file}\n" + "\n".join(tail)
        )

    return {
        "script": script_name,
        "command": cmd,
        "return_code": proc.returncode,
        "duration_sec": duration_sec,
        "log_file": str(log_file),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run project pipeline phases.")
    parser.add_argument(
        "--config",
        default="config/project_config.yml",
        help="Path to config file (JSON-formatted YAML).",
    )
    parser.add_argument(
        "--phases",
        nargs="+",
        default=None,
        help="Phases to run in order (example: --phases phase0 phase1).",
    )
    parser.add_argument(
        "--analysis",
        action="store_true",
        help="Run analysis_default_phases from config (typically phase2-phase7).",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)

    project_root = resolve_project_root(config_path=config_path, cfg=cfg)
    if args.phases:
        phases: List[str] = args.phases
    elif args.analysis:
        phases = cfg.get("pipeline", {}).get(
            "analysis_default_phases",
            ["phase2", "phase3", "phase4", "phase5", "phase6", "phase7"],
        )
    else:
        phases = cfg.get("pipeline", {}).get("default_phases", ["phase0", "phase1"])
    stop_on_error = bool(cfg.get("pipeline", {}).get("stop_on_error", True))
    logs_dir = resolve_path(project_root, cfg["outputs"].get("logs_dir", "outputs/logs"))

    phase_handlers = {
        "phase0": lambda: run_phase0(project_root=project_root, config_path=config_path),
        "phase1": lambda: run_phase1(project_root=project_root, config_path=config_path),
        "phase2": lambda: run_script_phase(project_root=project_root, config_path=config_path, phase="phase2", logs_dir=logs_dir),
        "phase3": lambda: run_script_phase(project_root=project_root, config_path=config_path, phase="phase3", logs_dir=logs_dir),
        "phase4": lambda: run_script_phase(project_root=project_root, config_path=config_path, phase="phase4", logs_dir=logs_dir),
        "phase5": lambda: run_script_phase(project_root=project_root, config_path=config_path, phase="phase5", logs_dir=logs_dir),
        "phase6": lambda: run_script_phase(project_root=project_root, config_path=config_path, phase="phase6", logs_dir=logs_dir),
        "phase7": lambda: run_script_phase(project_root=project_root, config_path=config_path, phase="phase7", logs_dir=logs_dir),
    }

    results: Dict[str, Any] = {}

    print(f"Project root: {project_root}")
    print(f"Running phases: {phases}")

    for phase in phases:
        if phase not in phase_handlers:
            msg = f"Unknown phase: {phase}"
            if stop_on_error:
                raise ValueError(msg)
            print(msg)
            continue

        print(f"\n--- Running {phase} ---")
        try:
            results[phase] = phase_handlers[phase]()
            print(f"{phase} completed")
        except Exception as exc:
            print(f"{phase} failed: {exc}")
            traceback.print_exc()
            if stop_on_error:
                raise

    qa_dir = resolve_path(project_root, cfg["outputs"]["qa_dir"])
    qa_dir.mkdir(parents=True, exist_ok=True)
    out_file = qa_dir / "pipeline_run_summary.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote run summary: {out_file}")


if __name__ == "__main__":
    main()
