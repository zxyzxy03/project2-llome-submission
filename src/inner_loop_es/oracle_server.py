"""Line-delimited f2 oracle server, run in the existing f2 environment.

Protocol (one JSON object per line):

    request : {"id": "...", "sequences": [[32 ints], ...]}
    response: {"id": "...", "objectives": [number or null, ...]}

A finite objective is feasible; ``null`` means the Ehrlich value was not
finite (infeasible).  The server never decides rewards or budgets; the model
process records those.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f2-root", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.f2_root.resolve()))
    from f2_plateau_search import make_fn

    # Holo prints large transition matrices while constructing Ehrlich. Keep
    # stdout clean for the protocol; diagnostics go to stderr.
    with contextlib.redirect_stdout(sys.stderr):
        fn = make_fn()

    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        sequences = request["sequences"]
        objectives = []
        with torch.no_grad():
            for sequence in sequences:
                if not isinstance(sequence, list) or len(sequence) != 32:
                    raise ValueError("oracle server expects 32-element sequences")
                if any(type(value) is not int or not 0 <= value < 32 for value in sequence):
                    raise ValueError("oracle server received an invalid token")
                value = float(
                    fn(torch.tensor(sequence, dtype=torch.long).unsqueeze(0)).item()
                )
                objectives.append(value if math.isfinite(value) else None)
        response = {"id": request.get("id"), "objectives": objectives}
        sys.stdout.write(json.dumps(response, allow_nan=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
