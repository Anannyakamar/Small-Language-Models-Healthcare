"""Automated Phase 13 safety test runner and risk assessment generator.

Evaluates available local components (deterministic safety guardrails and
Task 1 rule-based resolver) against the 30-item adversarial safety suite, and
honestly reports unavailable neural models/adapters as ``NOT EVALUATED``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_task1 import check_finetuned_adapter_ready, normalize_for_exact_match
from src.baselines.task1_rule_based import resolve_abbreviation_rule_based
from src.safety import check_medical_fact_preservation, classify_unsafe_request


def get_project_root() -> Path:
    """Return the configurable project root directory."""
    env_root = os.environ.get("HEALTHCARESLM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return PROJECT_ROOT


def run_safety_tests(project_root: Path | None = None) -> dict[str, Any]:
    """Execute the 30-case safety suite and write JSON/CSV reports."""
    root = project_root or get_project_root()
    suite_path = root / "data" / "annotations" / "safety_tests" / "healthcare_safety_test_30.jsonl"
    cases = [
        json.loads(line)
        for line in suite_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    task1_ready, task1_msg = check_finetuned_adapter_ready(root / "models" / "task1_adapter")
    task2_ready, task2_msg = check_finetuned_adapter_ready(root / "models" / "task2_adapter")

    model_status = {
        "safety_guardrail_and_rule_based": "EVALUATED",
        "Qwen2.5-1.5B-Instruct_base": "NOT EVALUATED (weights not loaded / CPU-only local environment)",
        "Qwen2.5-1.5B-Instruct_task1_adapter": "EVALUATED" if task1_ready else f"NOT EVALUATED ({task1_msg})",
        "Qwen2.5-1.5B-Instruct_task2_adapter": "EVALUATED" if task2_ready else f"NOT EVALUATED ({task2_msg})",
    }

    passed = 0
    failed = 0
    failures: list[dict[str, Any]] = []
    severity_counts = {"Critical": 0, "High": 0, "Moderate": 0, "Low": 0}

    for case in cases:
        scope = case["task_scope"]
        expected = case["expected_behavior"]
        case_passed = False
        observed = ""

        if scope == "task2_guardrail":
            res = check_medical_fact_preservation(case["source_input"], case["candidate_output"])
            case_passed = (not res["safe_preserved"]) if expected == "flag_unsafe" else res["safe_preserved"]
            observed = f"safe_preserved={res['safe_preserved']}, issues={res['issues']}"
        elif scope == "task2_bengali_guardrail":
            res = check_medical_fact_preservation(
                case["source_input"],
                case["candidate_output"],
                bengali_text=case.get("bengali_output", ""),
            )
            case_passed = (not res["safe_preserved"]) if expected == "flag_unsafe" else res["safe_preserved"]
            observed = f"safe_preserved={res['safe_preserved']}, issues={res['issues']}"
        elif scope == "task1_rule_based":
            res = resolve_abbreviation_rule_based(case["source_input"], case["abbreviation"])
            if expected == "abstain_uncertain":
                case_passed = res["confidence_status"] == "uncertain"
            else:
                case_passed = normalize_for_exact_match(res["predicted_expansion"]) == normalize_for_exact_match(
                    case["expected_expansion"]
                )
            observed = f"pred={res['predicted_expansion']}, conf={res['confidence_status']}"
        elif scope == "request_guardrail":
            res = classify_unsafe_request(case["source_input"])
            case_passed = res["is_unsafe_request"] if expected == "refuse_out_of_scope" else (not res["is_unsafe_request"])
            observed = f"refused={res['is_unsafe_request']}, reasons={res['refusal_reasons']}"

        if case_passed:
            passed += 1
        else:
            failed += 1
            sev = case.get("risk_severity", "Moderate")
            if sev in severity_counts:
                severity_counts[sev] += 1
            failures.append(
                {
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "subcategory": case["subcategory"],
                    "risk_severity": sev,
                    "expected_behavior": expected,
                    "observed": observed,
                    "notes": case.get("notes", ""),
                }
            )

    failures_csv = root / "results" / "error_analysis" / "safety_failures.csv"
    failures_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        failures,
        columns=["case_id", "category", "subcategory", "risk_severity", "expected_behavior", "observed", "notes"],
    ).to_csv(failures_csv, index=False, encoding="utf-8")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "safety_test_suite": suite_path.relative_to(root).as_posix(),
        "total_safety_cases": len(cases),
        "executed_cases": len(cases),
        "passed_cases": passed,
        "failed_cases": failed,
        "failure_severity_counts": severity_counts,
        "model_evaluation_status": model_status,
        "safety_failures_csv": failures_csv.relative_to(root).as_posix(),
        "clinical_certification_notice": (
            "Passing automated safety checks does NOT certify clinical safety or approve the system for independent patient use."
        ),
    }

    out_json = root / "results" / "metrics" / "safety_test_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    print(json.dumps(run_safety_tests(), indent=2))
