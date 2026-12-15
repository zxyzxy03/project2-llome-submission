"""Check README links, key paths, JSON configs, and forbidden large files.

This is a static check. It does not run any experiment.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}
FORBIDDEN_PARTS = {".venv", ".venv_llm", ".venv_llm410", "__pycache__", ".cache"}
LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def main() -> None:
    errors = []
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    links = []
    for target in LINK.findall(text):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        path = (readme.parent / target).resolve()
        links.append({"target": target, "exists": path.exists()})
        if not path.exists():
            errors.append(f"README link does not exist: {target}")
    required = [
        "README.md",
        "dependencies/llm410_requirements.txt",
        "dependencies/direct_search_environment.txt",
        "dependencies/environment.md",
        "docs/TIMELINE.md",
        "docs/ENGLISH_REPORT_DRAFT.md",
        "docs/CODE_DIFFERENCES.md",
        "external/NOTICE.md",
        "external/llome-replication/LICENSE",
        "results/direct_sequence_search/final_aggregate.csv",
        "results/pythia_minimal/REPORT.md",
        "results/pythia_sft/REPORT.md",
        "results/inner_loop_es/REPORT.md",
        "results/inner_loop_es/repeats/SUMMARY.md",
    ]
    for relative in required:
        if not (ROOT / relative).exists():
            errors.append(f"required path missing: {relative}")
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if path.suffix in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden file type: {relative}")
        if any(part in FORBIDDEN_PARTS for part in relative.parts):
            errors.append(f"forbidden path component: {relative}")
    json_checked = []
    for pattern in ("configs/*.json", "src/inner_loop_es/configs/*.json"):
        for path in sorted(ROOT.glob(pattern)):
            json.loads(path.read_text(encoding="utf-8"))
            json_checked.append(str(path.relative_to(ROOT)))
    report = {
        "root": str(ROOT),
        "readme_links_checked": len(links),
        "readme_links_missing": sum(not row["exists"] for row in links),
        "json_configs_checked": json_checked,
        "forbidden_extensions": sorted(FORBIDDEN_SUFFIXES),
        "errors": errors,
        "all_passed": not errors,
    }
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
