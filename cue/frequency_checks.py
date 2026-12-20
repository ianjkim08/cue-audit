"""Secondary split checks and a pure prior shift benchmark."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from .calibration_fit import LEVELS, offset
from .competence import SEEDS
from .matching import MODELS
from .replica_results import contrast
from .strong import PRIMARY


def unpenalized(z, y):
    if y.min() == y.max():
        raise ValueError("finite unpenalized shift unavailable")
    return brentq(
        lambda b: float(expit(z + b).sum() - y.sum()),
        -float(z.max()) - 60,
        60 - float(z.min()),
    )


def diagnostics(root=Path("calibrated")):
    import json

    rows = []
    max_error = 0.0
    for seed in SEEDS:
        for rate in PRIMARY:
            for model in MODELS:
                stem = root / "jobs" / f"{model}-{seed}-{rate}"
                meta = json.loads(stem.with_suffix(".json").read_bytes())["records"]
                with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
                    z = data["logits"]
                    p = data["prob"]
                y = pd.read_csv(stem.with_suffix(".csv.gz")).flip.to_numpy()
                cal = y[:128]
                truth = y[128:]
                for i, t in enumerate(LEVELS, 1):
                    if meta[i]["pct"] != t or meta[i]["arm"] != "weighted":
                        raise ValueError("grid order")
                    prior = z[0] + logit(t / 100) - logit(meta[0]["frequency"])
                    for kind, logits in [("prior", prior), ("weighted", z[i])]:
                        free = np.column_stack(
                            [
                                expit(s[128:] + unpenalized(s[:128], cal))
                                for s in logits.T
                            ]
                        )
                        if kind == "prior":
                            if i == 1:
                                reference = free
                            max_error = max(
                                max_error, float(abs(free - reference).max())
                            )
                            values = {
                                "raw": expit(logits[128:]),
                                "calibrated": np.column_stack(
                                    [
                                        expit(s[128:] + offset(s[:128], cal))
                                        for s in logits.T
                                    ]
                                ),
                            }
                        else:
                            values = {"raw": p[i, :, :2], "calibrated": p[i, :, 2:]}
                        values["unpenalized"] = free
                        for stage, v in values.items():
                            loss = (v - truth[:, None]) ** 2
                            for split, ix in [
                                ("all", slice(None)),
                                ("test", slice(0, 40)),
                                ("valid", slice(40, None)),
                            ]:
                                a, b = loss[ix].mean(0)
                                rows.append(
                                    dict(
                                        model=model,
                                        seed=seed,
                                        rate=rate,
                                        pct=t,
                                        kind=kind,
                                        stage=stage,
                                        split=split,
                                        base=a,
                                        probe=b,
                                        gain=a - b,
                                    )
                                )
    if max_error > 1e-9:
        raise ValueError("prior-shift cancellation failed")
    raw = pd.DataFrame(rows)
    out = []
    for (kind, stage, split), g in raw.groupby(["kind", "stage", "split"]):
        a = g.groupby(["seed", "model", "pct"]).gain.mean().unstack(["model", "pct"])
        x = (a["bert", 12] - a["roberta", 12]) - (a["bert", 2] - a["roberta", 2])
        result = contrast(x)
        if kind == "prior" and stage == "unpenalized":
            result = dict(gain=x.mean(), low=np.nan, high=np.nan, p=np.nan, wins=np.nan)
        out.append(dict(kind=kind, stage=stage, split=split, **result))
    return pd.DataFrame(out), max_error


if __name__ == "__main__":
    frame, err = diagnostics()
    print(frame.to_string(index=False), err)
