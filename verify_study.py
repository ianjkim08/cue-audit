"""Run the offline release checks from an extracted archive."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def verify():
    root = Path(__file__).resolve().parent
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        LOKY_MAX_CPU_COUNT="4",
        HF_HUB_OFFLINE="1",
    )

    def run(*args):
        print("Checking", " ".join(args), flush=True)
        subprocess.run([sys.executable, *args], cwd=root, env=env, check=True)

    run("check_release.py")
    run("readme_figures.py", "--check")
    run("-m", "pip", "check")
    run("-m", "contact.lens", "audit", "--check")
    run("-m", "contact.quality", "--check")
    run("-m", "contact.power", "--check")
    run("-m", "contact.analysis", "--check")
    run("-m", "contact.audit")
    run("-m", "contact.crosscheck")
    run("-m", "contact.replicate", "--check")
    run("-m", "contact.report", "--check")
    run("-m", "contact.transfer_stats", "--check")
    run("-m", "contact.transfer_audit", "--check")
    run("-m", "contact.transfer_report", "--check")
    run("-m", "contact.paired_stats", "--check")
    run("-m", "contact.paired_stats", "--brief", "--check")
    run("-m", "contact.paired_stats", "--common", "--check")
    run("-m", "contact.paired_replay", "--check")
    run("-m", "contact.paired_figures", "--check")
    run("-m", "demotrial.analysis", "--check")
    run("-m", "demotrial.audit")
    run("-m", "demotrial.report", "--check")
    run("-m", "longtasks.analysis", "--check")
    run("-m", "longtasks.audit")
    run("-m", "longtasks.report", "--check")
    run("-m", "sharedtasks.analysis", "--check")
    run("-m", "sharedtasks.audit")
    run("-m", "sharedtasks.report", "--check")
    run("-m", "family.analysis", "--check")
    run("-m", "family.audit")
    run("-m", "family.report", "--check")
    run("-m", "matched.analysis", "--check")
    run("-m", "matched.audit")
    run("-m", "matched.report", "--check")
    run("-m", "sweep.analysis", "--check")
    run("-m", "sweep.audit")
    run("-m", "sweep.report", "--check")
    run("-m", "steer.analysis", "--check")
    run("-m", "steer.audit")
    run("-m", "steer.report", "--check")
    run("-m", "blindspot.audit")
    run("-m", "blindspot.fit", "blind_study", "replay")
    run("-m", "blindspot.analysis", "--check")
    run("-m", "blindspot.report", "--check")
    run("-m", "field.audit")
    run("-m", "field.fit", "field_study", "replay")
    run("-m", "field.analysis", "--check")
    run("-m", "field.quantiles")
    run("-m", "field.report", "--check")
    run("-m", "review.audit")
    run("-m", "review.fit", "yield_study", "replay")
    run("-m", "review.analysis", "--check")
    run("-m", "review.report", "--check")
    run("audit_cross.py")
    run("audit_validation.py")
    run("cross_fit.py", "factorial", "replay")
    run("validation_fit.py", "validation", "replay")
    run("audit_policy.py")
    run("policy_fit.py", "policies", "replay")
    run("reminder_fit.py", "reminder", "replay")
    run("audit_safety.py")
    run("audit_horizon.py")
    run("safety_fit.py", "safety", "replay")
    run("audit_primary.py")
    run("audit_matching.py")
    run("audit_calibration.py")
    for suite in ("tests", "baseline"):
        run("-m", "unittest", "discover", "-s", suite)
    with TemporaryDirectory(prefix="verify-", dir=root) as work:
        run("-m", "cue", "smoke", "--root", str(Path(work) / "smoke"))
        run("-m", "cue.size_checks", "--output", str(Path(work) / "size.csv"))
        run("-m", "cue.replica_results", "--replay")
        run("-m", "cue.match_results", "--replay")
        run("-m", "cue.calibration_results", "--replay")
        run("-m", "cue", "verify")
        destination = str(Path(work) / "report")
        run("-m", "cue", "report", "--destination", destination)
        run("-m", "cue", "verify", "--destination", destination)
    run("check_release.py")
    print("Offline release checks passed.")


if __name__ == "__main__":
    verify()
