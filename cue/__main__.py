from argparse import ArgumentParser
from pathlib import Path

from .runner import execute


def main():
    p = ArgumentParser()
    p.add_argument("mode", choices=["run", "smoke", "reproduce", "verify", "report"])
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--transfer-root", type=Path, default=Path("transfer"))
    p.add_argument("--destination", type=Path)
    p.add_argument("--strong-root", type=Path, default=Path("competent"))
    p.add_argument("--curve-root", type=Path, default=Path("curve"))
    p.add_argument("--replication-root", type=Path, default=Path("replication"))
    p.add_argument("--matched-root", type=Path, default=Path("matched"))
    p.add_argument("--calibration-root", type=Path, default=Path("calibrated"))
    p.add_argument("--safety-root", type=Path, default=Path("safety"))
    p.add_argument("--policy-root", type=Path, default=Path("policies"))
    p.add_argument("--cross-root", type=Path, default=Path("factorial"))
    a = p.parse_args()
    if a.mode in ("run", "smoke", "reproduce"):
        execute(a.mode, a.root, a.workers)
    else:
        from .report import build

        build(
            a.root,
            a.mode == "verify",
            a.transfer_root,
            a.destination,
            a.strong_root,
            a.curve_root,
            a.replication_root,
            a.matched_root,
            a.calibration_root,
            a.safety_root,
            a.policy_root,
            a.cross_root,
        )


if __name__ == "__main__":
    main()
