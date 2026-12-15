"""Run the fixed repeated-seed experiment with validate-then-skip semantics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(
    os.environ.get("PROJECT2_ROOT", Path(__file__).resolve().parents[4])
).resolve()
CONFIG = "inner_loop_es/configs/inner_loop_es_f2.json"
ARMS = ("no_update", "fixed_gaussian_es", "adaptive_diagonal_es")
SEEDS = (20261214, 20261215, 20261216)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def starts_sha256() -> str:
    config = json.loads((CODE_ROOT / CONFIG).read_text(encoding="utf-8"))
    return sha256((PROJECT_ROOT / config["starts"]).resolve())


def validate(output: Path, seed: int, arm: str, expected_starts: str) -> tuple[bool, str]:
    summary_path = output / "summary.json"
    checkpoint_path = output / "checkpoint.pt"
    if not summary_path.exists():
        return False, "missing summary"
    if not checkpoint_path.exists():
        return False, "missing checkpoint"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "complete":
        return False, "summary is not complete"
    if summary.get("arm") != arm:
        return False, "arm mismatch"
    if summary.get("steps") != 20 or summary.get("pilot") is not False:
        return False, "not a completed 20-step formal run"
    if summary.get("search_seed") != seed:
        return False, "search seed mismatch"
    if summary.get("starts_sha256") != expected_starts:
        return False, "starts changed"
    identity = summary.get("identity", {})
    if identity.get("direction_seed") != seed:
        return False, "identity direction seed mismatch"
    if identity.get("starts_sha256") != expected_starts:
        return False, "identity starts mismatch"
    return True, "validated complete run"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "final_confirmation/inner_loop_es/repeats")
    args = parser.parse_args()
    expected_starts = starts_sha256()
    args.root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.root / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "config": CONFIG,
        "starts_sha256": expected_starts,
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "planned_runs": len(SEEDS) * len(ARMS),
        "planned_candidate_attempts": len(SEEDS) * len(ARMS) * 1296,
        "runs": {},
        "note": "Each arm starts from the same base+adapter parameters and the same cached-score snapshot.",
    }
    if manifest["starts_sha256"] != expected_starts:
        raise SystemExit("starts changed since the manifest was written; refusing to mix runs")
    for seed in args.seeds:
        for arm in ARMS:
            output = args.root / f"seed_{seed}" / arm
            valid, reason = validate(output, seed, arm, expected_starts) if output.exists() else (False, "missing output")
            key = f"{seed}/{arm}"
            if valid:
                manifest["runs"][key] = {"status": "skipped_validated", "reason": reason, "output": str(output)}
                print(json.dumps({"run": key, "status": "skipped_validated"}), flush=True)
                continue
            if output.exists() and any(output.iterdir()):
                raise SystemExit(f"incomplete or invalid existing run at {output}: {reason}")
            command = [
                sys.executable,
                "-m",
                "inner_loop_es.run_inner_loop_es",
                "--config",
                CONFIG,
                "--arm",
                arm,
                "--seed",
                str(seed),
                "--out",
                str(output),
            ]
            print(json.dumps({"run": key, "status": "starting", "command": command}), flush=True)
            manifest["runs"][key] = {"status": "running", "output": str(output), "command": command}
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            completed = subprocess.run(command, cwd=CODE_ROOT)
            if completed.returncode != 0:
                manifest["runs"][key] = {"status": "failed", "returncode": completed.returncode, "output": str(output)}
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                raise SystemExit(f"run failed: {key}")
            valid, reason = validate(output, seed, arm, expected_starts)
            if not valid:
                manifest["runs"][key] = {"status": "invalid_after_run", "reason": reason, "output": str(output)}
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                raise SystemExit(f"run did not validate: {key}: {reason}")
            manifest["runs"][key] = {"status": "completed_validated", "reason": reason, "output": str(output)}
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": str(manifest_path),
        "runs_recorded": len(manifest["runs"]),
        "planned_runs": manifest["planned_runs"],
        "planned_candidate_attempts": manifest["planned_candidate_attempts"],
    }, indent=2))


if __name__ == "__main__":
    main()
