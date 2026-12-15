"""CLI for one inner-loop ES arm."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from inner_loop_es.inner_loop import ARMS, PROJECT_ROOT, StopExperiment, load_config, run_arm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = load_config(args.config)
    steps = config["es"]["pilot_steps"] if args.pilot else config["es"]["formal_steps"]
    try:
        summary = run_arm(
            args.config,
            args.arm,
            args.out,
            steps=steps,
            pilot=args.pilot,
            resume=args.resume,
            device_name=args.device,
            seed_override=args.seed,
        )
    except StopExperiment as error:
        failure = {
            "arm": args.arm,
            "pilot": args.pilot,
            "status": "stopped",
            "reason": str(error),
        }
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "failure.json").write_text(
            json.dumps(failure, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(failure, indent=2, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps({
        "arm": summary["arm"],
        "pilot": summary["pilot"],
        "steps": summary["steps"],
        "probe_parameter_update_delta": summary["probe_parameter_update_delta"],
        "best_so_far_search_reward": summary["best_so_far_search_reward"],
        "oracle": summary["oracle"],
        "runtime_seconds": summary["runtime_seconds"],
        "peak_vram_allocated_mib": summary["peak_vram_allocated_mib"],
        "summary": str(
            (args.out if args.out.is_absolute() else PROJECT_ROOT / args.out) / "summary.json"
        ),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
