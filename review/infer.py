"""Use the archived GPU pipeline with the registered case stream."""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import validation_generate as engine

from .cases import cases, messages


def run(key, source, dest, phase):
    if phase == "test":
        lock = json.loads((dest / "forecast-lock.json").read_bytes())
        for name, digest in lock.items():
            path = dest / name if name in ("lock.json", "text.csv") else Path(name)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(name)
        if (
            not {"lock.json", "text.csv", "review/infer.py", "review/cases.py"}
            <= lock.keys()
        ):
            raise ValueError("Incomplete forecast lock")
    with patch.multiple(engine, cases=cases, messages=messages):
        engine.run(key, source, dest, phase)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
