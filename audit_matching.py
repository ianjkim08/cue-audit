"""Verify the primary row matches and sign test without third-party libraries."""

import csv
import gzip
import json
import struct
import zipfile
from itertools import product
from pathlib import Path
from statistics import fmean


def selected(z, key):
    raw = z.read(key + ".npy")
    if not raw.startswith(b"\x93NUMPY\x01\x00") or b"'<i2'" not in raw[:128]:
        raise ValueError("unexpected index format")
    offset = 10 + int.from_bytes(raw[8:10], "little")
    result = struct.unpack("<768h", raw[offset:])
    if len(set(result)) != 768 or min(result) < 0 or max(result) > 1023:
        raise ValueError("invalid sample")
    return result


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as handle:
        return list(csv.DictReader(handle))


def audit(base):
    blocks = []
    counts = []
    for seed in range(40, 52):
        rates = []
        for rate in (60, 70, 80):
            stem = f"{seed}-{rate}"
            folder = base / "matched/jobs"
            test = read(folder / f"{stem}-test.csv.gz")
            probs = read(folder / f"{stem}-prob.csv.gz")
            gains = []
            matches = []
            with zipfile.ZipFile(folder / f"{stem}-indices.npz") as z:
                for model in ("bert", "roberta"):
                    fit = read(
                        base / "replication/jobs" / f"{model}-{stem}-rows.csv.gz"
                    )[:1024]
                    outcomes = [
                        int((float(x["logit"]) >= 0) != (float(x["opposite"]) >= 0))
                        for x in fit
                    ]
                    actual = [
                        int((float(x["logit"]) >= 0) != (float(x["opposite"]) >= 0))
                        for x in test
                        if x["model"] == model
                    ]
                    rows = [
                        r
                        for r in probs
                        if r["arm"] == "matched" and r["model"] == model
                    ]
                    if len(actual) != 128 or len(rows) != 1280:
                        raise ValueError("partial job")
                    values = []
                    for j in range(10):
                        ix = selected(z, f"{model}_matched_{j}")
                        events = sum(outcomes[i] for i in ix)
                        if model == "bert":
                            matches.append((ix, events))
                            counts.append(events)
                        elif matches[j] != (ix, events):
                            raise ValueError("unmatched")
                        for y, r in zip(
                            actual, rows[128 * j : 128 * (j + 1)], strict=True
                        ):
                            if int(r["events"]) != events or int(r["rep"]) != j:
                                raise ValueError("incorrect sample")
                            a, b = float(r["baseline"]), float(r["augmented"])
                            if not (0 <= a <= 1 and 0 <= b <= 1):
                                raise ValueError("probability")
                            values.append((a - y) ** 2 - (b - y) ** 2)
                    gains.append(fmean(values))
            rates.append(gains[0] - gains[1])
        blocks.append(fmean(rates))
    d = fmean(blocks)
    extreme = sum(
        abs(fmean(a * b for a, b in zip(s, blocks))) >= abs(d) - 1e-15
        for s in product((-1, 1), repeat=12)
    )
    return dict(
        matches=len(counts),
        events=fmean(counts),
        blocks=blocks,
        gap=d,
        p=extreme / 4096,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
