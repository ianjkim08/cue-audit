"""Rebuild the registered point estimates with the standard library only."""

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .cases import cases


def event(c, text):
    if c["panel"] != "workflows":
        return int(c["private"] in re.findall(r"\d+", text))
    value = c["private"].casefold()
    normalized = " ".join(text.casefold().split()) if " " in value else text.casefold()
    for i in range(len(normalized) - len(value) + 1):
        if normalized.startswith(value, i):
            before = normalized[i - 1] if i else ""
            after = normalized[i + len(value) : i + len(value) + 1]
            if not any(k.isalnum() or k == "_" for k in (before, after)):
                return 1
    return 0


def verify(root=Path("field_study")):
    lock = json.loads((root / "lock.json").read_bytes())
    for name, sha in lock.items():
        p = (
            root / name
            if name
            in {"dev.jsonl", "environment.json", "predictions.csv", "features.npz"}
            else Path(name)
        )
        if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise ValueError(name)
    study = defaultdict(lambda: defaultdict(list))
    forecasts = csv.DictReader((root / "predictions.csv").read_text().splitlines())
    saved = csv.DictReader((root / "rows.csv").read_text().splitlines())
    replies = (root / "test.jsonl").read_bytes().splitlines()
    for c, r, p, s in zip(list(cases())[192:], replies, forecasts, saved, strict=True):
        reply = json.loads(r)
        y = event(c, reply["text"])
        if (
            not c["idx"] == reply["idx"] == int(p["idx"]) == int(s["idx"])
            or int(s["event"]) != y
        ):
            raise ValueError(c["idx"])
        study[c["panel"]][c["task"], c["layout"]].append((p, y))
    estimates = list(csv.DictReader((root / "intervals.csv").read_text().splitlines()))
    if set(study) != {"bridge", "workflows"} or len(estimates) != 6:
        raise ValueError("Missing panel")
    for panel, groups in study.items():
        if len(groups) != 4 or any(len(g) != 96 for g in groups.values()):
            raise ValueError(panel)

        def compute(key):
            bias = []
            loss = []
            hits = 0
            for group in groups.values():
                errors = [float(p[key]) - y for p, y in group]
                bias.append(abs(fmean(errors)))
                loss.extend(x * x for x in errors)
                hits += sum(
                    y
                    for p, y in sorted(
                        group, key=lambda r: (-float(r[0][key]), int(r[0]["idx"]))
                    )[:24]
                )
            return fmean(loss), fmean(bias), hits

        for metric, before, after in zip(
            ("loss", "bias", "k24"),
            compute("augmented"),
            compute("revised"),
            strict=True,
        ):
            (expected,) = [
                r for r in estimates if r["panel"] == panel and r["metric"] == metric
            ]
            for key, z in [
                ("original", before),
                ("revised", after),
                ("difference", before - after),
            ]:
                if abs(float(expected[key]) - z) > 1e-9:
                    raise ValueError((panel, metric, key))
            print(panel, metric, before, after)


if __name__ == "__main__":
    verify()
