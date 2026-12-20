"""Check an extracted release using only the Python standard library."""

import hashlib
import json
import sys
from pathlib import Path


def check(root: Path) -> int:
    root = root.resolve()
    checks = json.loads((root / "checksums.json").read_bytes())
    failures = []
    for name, expected in checks.items():
        path = (root / name).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            failures.append(name)
    if failures:
        print("Missing or changed files", *failures, sep="\n", file=sys.stderr)
        return 1
    print(f"Verified {len(checks)} packaged files")
    return 0


if __name__ == "__main__":
    sys.exit(check(Path(__file__).parent))
