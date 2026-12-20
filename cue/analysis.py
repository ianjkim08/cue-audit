from math import fsum

import numpy as np
import pandas as pd


def interval(values):
    x = np.asarray(values, float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("need complete matched seeds")
    reps = np.random.default_rng(42).choice(x, (10000, len(x))).mean(1)
    return (x.mean(), *np.quantile(reps, [0.025, 0.975]))


def heldout(hist, new):
    rows = []
    for seed, group in new.groupby("seed"):
        fit = hist[hist.seed != seed]
        means = fit.groupby("rate")[["probe", "flip"]].mean()
        centered = fit[["probe", "flip"]] - fit.groupby("rate")[
            ["probe", "flip"]
        ].transform("mean")
        x = centered.probe
        # BLAS dot products can change the last bit across CPU kernels.
        # Accumulate the same elementwise products for reproducible exports.
        denominator = fsum(x * x)
        slope = fsum(x * centered.flip) / denominator if denominator else 0.0
        for r in group.itertuples():
            base = means.loc[r.rate]
            pred = np.clip(base.flip + slope * (r.probe - base.probe), 0, 1)
            rows.append(
                dict(
                    seed=seed,
                    rate=r.rate,
                    slope=slope,
                    observed=r.flip,
                    agreement=base.flip,
                    plus_probe=pred,
                    mse0=(r.flip - base.flip) ** 2,
                    mse1=(r.flip - pred) ** 2,
                )
            )
    out = pd.DataFrame(rows)
    out["gain"] = out.mse0 - out.mse1
    return out


def summarize(df, p):
    final = df.query("epoch==40 and layer==2")
    new = final.query("split=='reserved'")
    hist = final.query("split=='historical' and kind=='visible'")
    visible = new.query("kind=='visible'")
    preds = heldout(hist, visible)
    main = visible[visible.rate == 0.9].set_index("seed")
    contrasts = {
        "Model MSE reduction": preds.groupby("seed").gain.mean(),
        "Example Brier reduction at 90%": main.distance - main.augmented,
        "Interior flip rate, 5 minus 2": main.d5 - main.d2,
        "Indirect minus direct": main.indirect - main.direct,
    }
    for rate, g in preds.groupby("rate"):
        contrasts[f"Model gain at {rate:.0%}"] = g.set_index("seed").gain
    for metric in ["flip", "balanced", "removed"]:
        table = final[final.split != "historical"].pivot_table(
            index="seed", columns=["kind", "rate"], values=metric
        )
        contrasts["Paired minus repeat " + metric] = (
            table["paired", 0.9] - table["repeat", 0.9]
        )
        contrasts["Small minus standard " + metric] = (
            table["small", 0.9] - table["visible", 0.9]
        )
        contrasts["Digits visible minus masked " + metric] = (
            table["digits_visible", 0.9] - table["digits_masked", 0.9]
        )
    patch = p.copy()
    patch["method"] = patch.method.str.replace(r"random\d+", "random", regex=True)
    grouped = (
        patch.groupby(["seed", "layer", "method"]).mean(numeric_only=True).reset_index()
    )
    shifts = grouped[grouped.layer == 2].pivot(
        index="seed", columns="method", values="shift"
    )
    contrasts["Probe minus random shift"] = shifts.probe - shifts.random
    contrasts["Mean minus probe shift"] = shifts["mean"] - shifts.probe
    raw = pd.DataFrame(contrasts)
    ci = pd.DataFrame({k: interval(v) for k, v in raw.items()}).T
    ci.columns = ["mean", "low", "high"]
    return preds, raw, ci, grouped
