"""Record the hardware and environment used for the Pythia-410M minimal check."""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path

import psutil
import torch

OUT = Path(__file__).resolve().parent / "minimal_410m" / "hardware.json"


def main() -> None:
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(str(Path(__file__).resolve().parent.parent))
    nvidia = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.free",
            "--format=csv,noheader",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    gpu = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "cuda_version": torch.version.cuda,
            "total_bytes": int(total),
            "free_bytes_at_snapshot": int(free),
            "major": props.major,
            "minor": props.minor,
            "multi_processor_count": props.multi_processor_count,
        }
    payload = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_bytes": int(memory.total),
        "ram_available_bytes": int(memory.available),
        "disk_total_bytes": int(disk.total),
        "disk_free_bytes": int(disk.free),
        "nvidia_smi": nvidia.stdout.strip() if nvidia.returncode == 0 else None,
        "nvidia_smi_error": nvidia.stderr.strip() if nvidia.returncode != 0 else None,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": gpu,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
