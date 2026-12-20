"""Independent standard-library audit of the prospective endpoint and offset equations."""

import csv
import gzip
import itertools
import json
import math
import struct
import zipfile
from pathlib import Path
from statistics import fmean


def values(archive, key, n):
    raw = archive.read(key + ".npy")
    if not raw.startswith(b"\x93NUMPY\x01\x00") or b"'<f8'" not in raw[:128]:
        raise ValueError("unexpected numeric format")
    return struct.unpack_from(f"<{n}d", raw, 10 + int.from_bytes(raw[8:10], "little"))


def sigmoid(x):
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def audit(root):
    ids = json.loads((root / "manifest.json").read_bytes())["ids"]
    if (
        len(set(d["article"] for d in ids)) != 2496
        or [d["split"] for d in ids]
        != (["train"] * 128 + ["test"] * 40 + ["valid"] * 40) * 12
    ):
        raise ValueError("split overlap")
    blocks = []
    errors = []
    for seed in range(40, 52):
        rates = []
        for rate in (60, 70, 80):
            effects = []
            for m in ("bert", "roberta"):
                stem = root / "jobs" / f"{m}-{seed}-{rate}"
                with gzip.open(stem.with_suffix(".csv.gz"), "rt") as f:
                    y = [
                        int((float(r["logit"]) >= 0) != (float(r["opposite"]) >= 0))
                        for r in csv.DictReader(f)
                    ]
                with zipfile.ZipFile(stem.with_suffix(".npz")) as f:
                    z = values(f, "logits", 25 * 208 * 2)
                    p = values(f, "prob", 25 * 80 * 4)
                gains = {}
                for i, r in enumerate(
                    json.loads(stem.with_suffix(".json").read_bytes())["records"]
                ):
                    if r["arm"] != "weighted":
                        continue
                    if abs(r["frequency"] - r["pct"] / 100) > 1e-12:
                        raise ValueError("bad target")
                    losses = []
                    for k, b in enumerate(r["shift"]):
                        col = z[i * 416 + k : (i + 1) * 416 : 2]
                        residual = (
                            sum(sigmoid(x + b) for x in col[:128])
                            - sum(y[:128])
                            + b / 4
                        )
                        errors.append(abs(residual))
                        pred = p[i * 320 + 2 + k : (i + 1) * 320 : 4]
                        if any(
                            abs(sigmoid(x + b) - q) > 1e-12
                            for x, q in zip(col[128:], pred, strict=True)
                        ):
                            raise ValueError("wrong calibrated probabilities")
                        losses.append(
                            fmean(
                                (v - q) ** 2 for v, q in zip(y[128:], pred, strict=True)
                            )
                        )
                    gains[r["pct"]] = losses[0] - losses[1]
                if sorted(gains) != [2, 5, 8, 12]:
                    raise ValueError("incomplete grid")
                effects.append(gains[12] - gains[2])
            rates.append(effects[0] - effects[1])
        blocks.append(fmean(rates))
    if max(errors) > 1e-9:
        raise ValueError("calibration equation failed")
    effect = fmean(blocks)
    extreme = sum(
        abs(fmean(x * s for x, s in zip(blocks, sign))) >= abs(effect) - 1e-14
        for sign in itertools.product((-1, 1), repeat=12)
    )
    return dict(
        blocks=blocks, effect=effect, p=extreme / 4096, score_residual=max(errors)
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent / "calibrated"), indent=2))
