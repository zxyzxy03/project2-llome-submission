"""Build provenance and SHA-256 manifests for the final-confirmation archive.

Read-only with respect to the existing experiment results.  Writes only inside
final_confirmation/.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
ZIP = Path.home() / "Downloads" / "Project2-6617-changes-acceleration.zip"
EXTRACTED = BASE / "project2_6617_extracted" / "Project2-6617-changes-acceleration"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    source_files = [
        "f2_final_confirm.py",
        "f2_plateau_search.py",
        "f2_adaptive_es.py",
        "f2_adaptive_es_search.py",
        "f2_final_config.json",
        "f2_adaptive_es_frozen_config.json",
        "f2_adaptive_es_gradient_checks_lowdim.json",
        "f2_adaptive_es_gradient_checks.json",
        "f2_final_validation.json",
        "f2_final_call_ledger.json",
        "f2_final_call_account.json",
        "f2_final_selfcheck.json",
        "f2_final_per_seed.csv",
        "f2_final_aggregate.csv",
        "f2_final_comparisons.csv",
        "f2_final_comparisons_aggregate.csv",
        "f2_final_sigma_summary.csv",
        "f2_final_report.md",
    ]
    source_hashes = {}
    for name in source_files:
        path = BASE / name
        if path.exists():
            source_hashes[name] = {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }

    final_config = json.loads(
        (BASE / "f2_final_config.json").read_text(encoding="utf-8")
    )
    verification = json.loads(
        (OUT / "verification.json").read_text(encoding="utf-8")
    )

    repo_files = {}
    for name in ["AGENTS.md", "README.md", "our_codes/README.md", "our_codes/MARGE_410M.md"]:
        path = EXTRACTED / name
        if path.exists():
            repo_files[name] = {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }

    minimal_code_files = {}
    minimal_code_root = EXTRACTED / "our_codes" / "minimal_410m"
    for name in [
        "download_model.py",
        "prepare_inputs.py",
        "generate.py",
        "score.py",
    ]:
        path = minimal_code_root / name
        if path.exists():
            minimal_code_files[name] = {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }

    minimal_summary = None
    minimal_summary_path = OUT / "minimal_410m" / "summary.json"
    if minimal_summary_path.exists():
        minimal_summary = json.loads(minimal_summary_path.read_text(encoding="utf-8"))

    archive_files = {}
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name not in {
            "hashes.json",
            "hashes.txt",
            "provenance.json",
        }:
            archive_files[str(path.relative_to(OUT)).replace("\\", "/")] = {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_zip": {
            "path": str(ZIP),
            "exists": ZIP.exists(),
            "sha256": sha256(ZIP) if ZIP.exists() else None,
            "bytes": ZIP.stat().st_size if ZIP.exists() else None,
        },
        "extracted_repository": {
            "path": str(EXTRACTED),
            "files_read_for_conventions": repo_files,
            "modified_llome_replication": False,
        },
        "final_configuration": {
            "source_path": str(BASE / "f2_final_config.json"),
            "archived_copy": "final_config.json",
            "source_file_sha256": source_hashes["f2_final_config.json"]["sha256"],
            "canonical_frozen_config_sha256": final_config["frozen_config_sha256"],
            "derived_from_development_frozen_config": str(
                BASE / "f2_adaptive_es_frozen_config.json"
            ),
            "development_frozen_config_file_sha256": source_hashes[
                "f2_adaptive_es_frozen_config.json"
            ]["sha256"],
            "instance_seed": final_config["instance_seed"],
            "seeds": final_config["seeds"],
            "groups": final_config["groups"],
            "budget_per_run": final_config["budget_per_run"],
            "planned_real_calls": final_config["planned_real_calls"],
        },
        "code_sha256": final_config["code_sha256"],
        "existing_final_results": {
            "status": "complete and verified; no rerun",
            "completed_artifacts_utc": "2026-12-07T14:56:57Z",
            "verified_utc": datetime.now(timezone.utc).isoformat(),
            "verification_report": "verification.json",
            "all_passed": verification["all_passed"],
            "validated_runs": verification["validated_runs"],
            "history_rows": verification["history_rows"],
            "new_calls_this_verification": 0,
            "historical_new_calls": 150000,
            "reused_results": 0,
            "skipped_due_to_complete_match": True,
        },
        "seed_semantics": (
            "Seeds 100-109 are search-RNG repetitions on the same fixed f2 "
            "instance random_seed=50494; they are not 10 task instances."
        ),
        "development_not_rerun": True,
        "minimal_410m": {
            "check": "base Pythia-410M Transformers load/generation on eight feasible f2 starts",
            "code_root": str(minimal_code_root),
            "code_files": minimal_code_files,
            "results_root": str(OUT / "minimal_410m"),
            "model_revision": "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
            "model_safetensors_sha256": "3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b",
            "model_safetensors_bytes": 911373632,
            "new_model_download": True,
            "independent_environment": ".venv_llm410",
            "full_llome_pipeline": False,
            "sft_marge_vllm_started": False,
            "accounting_separate_from_final_confirmation": True,
            "primary_diagnostic": "instruction prompt, temperature 0.3, top-p 0.9, 160 new tokens",
            "primary_summary": minimal_summary,
            "minimal_check_actual_new_oracle_calls": (
                minimal_summary["oracle_accounting"]["minimal_check_actual_new_oracle_calls"]
                if minimal_summary
                else None
            ),
            "final_confirmation_new_calls_this_round": 0,
        },
        "source_files": source_hashes,
        "archive_files": archive_files,
    }

    (OUT / "provenance.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = ["# SHA-256 manifest", ""]
    lines.append("## Source experiment files (current project root)")
    for name, info in source_hashes.items():
        lines.append(f"{info['sha256']}  {name}")
    lines.append("")
    lines.append("## Archived final-confirmation files")
    for name, info in archive_files.items():
        lines.append(f"{info['sha256']}  final_confirmation/{name}")
    lines.append("")
    lines.append("## Source zip")
    if payload["source_zip"]["sha256"]:
        lines.append(f"{payload['source_zip']['sha256']}  {ZIP}")
    lines.append("")
    (OUT / "hashes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "hashes.json").write_text(
        json.dumps(
            {
                "created_utc": payload["created_utc"],
                "source_files": source_hashes,
                "archive_files": archive_files,
                "source_zip": payload["source_zip"],
                "repository_convention_files": repo_files,
                "minimal_410m_code_files": minimal_code_files,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "all_passed": verification["all_passed"],
                "source_file_count": len(source_hashes),
                "archive_file_count": len(archive_files),
                "zip_sha256": payload["source_zip"]["sha256"],
                "final_config_file_sha256": payload["final_configuration"][
                    "source_file_sha256"
                ],
                "final_config_canonical_sha256": payload["final_configuration"][
                    "canonical_frozen_config_sha256"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
