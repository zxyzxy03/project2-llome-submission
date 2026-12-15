"""Read-only verification of the completed f2 final confirmation.

This script never calls the f2 objective.  It imports the frozen production
runner, validates every saved per-run checkpoint, and writes a verification
report inside this directory only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import f2_final_confirm as final  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count_csv_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def main() -> None:
    errors: list[str] = []
    config = final.load_frozen_config()
    final.verify_frozen(config)

    dev_config = json.loads(
        (BASE / "f2_adaptive_es_frozen_config.json").read_text(encoding="utf-8")
    )
    if config["methods"] != dev_config["methods"]:
        errors.append("final methods differ from the development frozen methods")
    if config["shared"] != dev_config["shared"]:
        errors.append("final shared settings differ from development")
    if config["f2_config"] != dev_config["f2_config"]:
        errors.append("final f2 instance differs from development")

    checks: dict[str, dict] = {}
    init_by_seed: dict[str, set[str]] = {}
    total_history_rows = 0
    total_sigma_rows = 0
    for seed in final.FINAL_SEEDS:
        init_by_seed[str(seed)] = set()
        for group in final.GROUPS:
            method = final.GROUP_METHOD[group]
            saved, reason = final.validate_saved_checkpoint(seed, group, method, config)
            if saved is None:
                errors.append(f"{seed}:{group}: {reason}")
                continue
            checks[f"{seed}:{group}"] = saved["check"]
            total_history_rows += len(saved["history"])
            total_sigma_rows += len(saved["sigma"])
            init_by_seed[str(seed)].add(saved["history"][0]["candidate_seq"])
            if len(saved["history"]) != final.BUDGET:
                errors.append(f"{seed}:{group}: history row count")
            if len(saved["summary"]) != 1:
                errors.append(f"{seed}:{group}: summary row count")
            if not saved["check"].get("all_ok"):
                errors.append(f"{seed}:{group}: check failed")

    if len(checks) != 30:
        errors.append(f"validated runs={len(checks)}, expected 30")
    if total_history_rows != 150000:
        errors.append(f"history rows={total_history_rows}, expected 150000")
    if total_sigma_rows != 10 * 625:
        errors.append(f"sigma rows={total_sigma_rows}, expected 6250")
    if any(len(values) != 1 for values in init_by_seed.values()):
        errors.append("methods within a seed do not share one initialization")

    validation = json.loads(
        (BASE / "f2_final_validation.json").read_text(encoding="utf-8")
    )
    account = json.loads(
        (BASE / "f2_final_call_account.json").read_text(encoding="utf-8")
    )
    ledger = json.loads(
        (BASE / "f2_final_call_ledger.json").read_text(encoding="utf-8")
    )
    selfcheck = json.loads(
        (BASE / "f2_final_selfcheck.json").read_text(encoding="utf-8")
    )

    if not validation.get("all_passed"):
        errors.append("saved final validation is not all_passed")
    if validation.get("runs_checked") != 30:
        errors.append("saved validation runs_checked")
    if validation.get("total_rows") != 150000:
        errors.append("saved validation total_rows")
    if validation.get("frozen_config_sha256") != config["frozen_config_sha256"]:
        errors.append("saved validation config hash")
    if validation.get("unique_init_sequences") != 1:
        errors.append("saved validation unique init sequences")
    if len(ledger.get("invocations", [])) != 1:
        errors.append("ledger invocation count")
    if ledger.get("total_new_calls") != 150000:
        errors.append("ledger total new calls")
    if account["final_confirmation"]["actual_new_calls"] != 150000:
        errors.append("call account final actual calls")
    if account["final_confirmation"]["reused_results"] != 0:
        errors.append("call account final reused results")
    if not selfcheck.get("all_passed"):
        errors.append("saved selfcheck did not pass")
    if selfcheck.get("config_sha256") != config["frozen_config_sha256"]:
        errors.append("selfcheck config hash")

    expected_rows = {
        "f2_final_per_seed.csv": 30,
        "f2_final_aggregate.csv": 3,
        "f2_final_comparisons.csv": 30,
        "f2_final_comparisons_aggregate.csv": 3,
        "f2_final_summary.csv": 30,
        "f2_final_sigma_history.csv": 6250,
    }
    row_counts = {}
    for name, expected in expected_rows.items():
        path = BASE / name
        if not path.exists():
            errors.append(f"missing {name}")
            continue
        rows = count_csv_rows(path)
        row_counts[name] = rows
        if rows != expected:
            errors.append(f"{name}: rows={rows}, expected {expected}")

    payload = {
        "check": "read-only verification of the completed final confirmation",
        "f2_real_calls": 0,
        "source_final_config": str(BASE / "f2_final_config.json"),
        "source_development_frozen_config": str(BASE / "f2_adaptive_es_frozen_config.json"),
        "final_config_raw_sha256": sha256(BASE / "f2_final_config.json"),
        "final_config_canonical_sha256": config["frozen_config_sha256"],
        "development_frozen_config_raw_sha256": sha256(
            BASE / "f2_adaptive_es_frozen_config.json"
        ),
        "code_sha256": config["code_sha256"],
        "seeds": final.FINAL_SEEDS,
        "groups": final.GROUPS,
        "budget_per_run": final.BUDGET,
        "validated_runs": len(checks),
        "history_rows": total_history_rows,
        "sigma_rows": total_sigma_rows,
        "unique_initialization_sequences_by_seed": {
            seed: len(values) for seed, values in init_by_seed.items()
        },
        "row_counts": row_counts,
        "ledger_invocations": len(ledger.get("invocations", [])),
        "ledger_total_new_calls": ledger.get("total_new_calls"),
        "all_passed": not errors,
        "errors": errors,
        "checks": checks,
    }
    (OUT / "verification.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(
        {
            "all_passed": payload["all_passed"],
            "validated_runs": payload["validated_runs"],
            "history_rows": payload["history_rows"],
            "sigma_rows": payload["sigma_rows"],
            "ledger_total_new_calls": payload["ledger_total_new_calls"],
            "errors": errors,
        },
        ensure_ascii=False,
        indent=2,
    ))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
