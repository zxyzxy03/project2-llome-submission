"""Download the pinned Pythia-410M snapshot used by the minimal check.

Only the safetensors weights and tokenizer/config files are downloaded.  The
repository's alternate ``pytorch_model.bin`` is intentionally skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "EleutherAI/pythia-410m"
REVISION = "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"
ALLOW_PATTERNS = [
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]
EXPECTED = {
    "model.safetensors": {
        "bytes": 911373632,
        "sha256": "3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b",
    }
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=args.output_dir,
        allow_patterns=ALLOW_PATTERNS,
    )

    files = {}
    for path in sorted(args.output_dir.iterdir()):
        if path.is_file() and path.name in ALLOW_PATTERNS:
            files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}

    errors = []
    for name, expected in EXPECTED.items():
        actual = files.get(name)
        if actual is None:
            errors.append(f"missing {name}")
        elif actual["bytes"] != expected["bytes"] or actual["sha256"] != expected["sha256"]:
            errors.append(f"{name} does not match the pinned size/hash")

    manifest = {
        "repo_id": REPO_ID,
        "revision": REVISION,
        "output_dir": str(args.output_dir.resolve()),
        "files": files,
        "expected": EXPECTED,
        "all_passed": not errors,
        "errors": errors,
        "download_note": "pytorch_model.bin intentionally not downloaded; model.safetensors is used.",
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
