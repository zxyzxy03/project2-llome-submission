"""Model-side bridge to the f2 oracle subprocess."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


class OracleBridge:
    def __init__(
        self,
        *,
        python_executable: Path,
        server_script: Path,
        f2_root: Path,
        log_path: Path,
        cwd: Path | None = None,
    ) -> None:
        self.python_executable = Path(python_executable)
        self.server_script = Path(server_script)
        self.f2_root = Path(f2_root)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("w", encoding="utf-8")
        self._process = subprocess.Popen(
            [
                str(self.python_executable),
                str(self.server_script),
                "--f2-root",
                str(self.f2_root),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=str(cwd) if cwd is not None else None,
        )
        self.requests = 0
        self.sequences = 0

    def evaluate(self, sequences: list[tuple[int, ...]]):
        if self._process.poll() is not None:
            raise RuntimeError("oracle server exited before request")
        request_id = f"request-{self.requests}"
        payload = {
            "id": request_id,
            "sequences": [list(sequence) for sequence in sequences],
        }
        assert self._process.stdin is not None and self._process.stdout is not None
        self._process.stdin.write(json.dumps(payload) + "\n")
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError(f"oracle server returned no response for {request_id}")
        response = json.loads(line)
        if response.get("id") != request_id:
            raise RuntimeError(f"oracle response id mismatch: {response.get('id')}")
        objectives = response["objectives"]
        if len(objectives) != len(sequences):
            raise RuntimeError("oracle server returned the wrong number of objectives")
        self.requests += 1
        self.sequences += len(sequences)
        return objectives

    def close(self) -> None:
        process = getattr(self, "_process", None)
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.close()
            process.wait(timeout=10)
        except Exception:
            process.terminate()
        finally:
            self._log.close()
            self._process = None
