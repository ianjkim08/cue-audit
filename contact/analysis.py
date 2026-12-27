"""Paired inference as specified in CONTACT_PLAN. Each row is a document."""

import sys

import numpy as np
from scipy.stats import beta, binomtest

from review.analysis import render

from .design import DIAG, MODELS, PRIVATE, ROOT, ROWS, SOURCES, read, select
from .masking import fixtures, literal, normalized


def upper(k: int, n: int, alpha: float = 0.05) -> float:
    if not 0 <= k <= n or n <= 0:
        raise ValueError("invalid count")
    return 1.0 if k == n else float(beta.ppf(1 - alpha, k + 1, n - k))


def agreement(a, b):
    counts: np.ndarray = np.zeros((2, 2), int)
    for i, j in zip(a, b, strict=True):
        counts[i, j] += 1
    n = int(counts.sum())
    expected = int(counts.sum(0) @ counts.sum(1))
    same = int(counts.trace())
    return dict(
        n=n,
        nn=int(counts[0, 0]),
        ny=int(counts[0, 1]),
        yn=int(counts[1, 0]),
        yy=int(counts[1, 1]),
        agree=same / n,
        kappa=(same * n - expected) / (n * n - expected)
        if expected != n * n
        else "undefined",
    )


def bounds(x: np.ndarray) -> tuple[float, float]:
    ids = np.random.default_rng(4102).integers(len(x), size=(50000, len(x)))
    a, b = np.quantile(x[ids].mean(1), [0.025, 0.975])
    return float(a), float(b)


def contrast(y):
    c = y["p"] - y["base"]
    b = y["p"] - y["m"] - (y["ap"] - y["am"] + y["bp"] - y["bm"]) / 2
    add, remove = int(sum(c > 0)), int(sum(c < 0))
    k = add + remove
    p = float(binomtest(add, k).pvalue) if k else 1.0
    lo, hi = bounds(c)
    bl, bh = bounds(b)
    u = upper(k, len(c), 0.05 / 8)
    return dict(
        removed=remove,
        added=add,
        C=c.mean(),
        lo=lo,
        hi=hi,
        pvalue=p,
        B=b.mean(),
        B_low=bl,
        B_high=bh,
        switch_upper=u,
        equivalent=u < 0.05,
        passes=bool(c.mean() < 0 and p < 0.05 / 8 and hi < 0 and bh < 0),
    )


def evaluate():
    packet = read(ROOT / "packet.json")
    links = {(m, i): c for m, i, c in read(ROOT / "mapping.json")}
    scores = {
        f.__name__: {r["code"]: f(r["target"], r["reply"]) for r in packet}
        for f in (literal, normalized)
    }
    for judge in ("phi", "smol"):
        scores[judge] = {
            r["code"]: r["positive"] for r in read(ROOT / (judge + "_ratings.json"))
        }
    tables: dict[str, list[dict]] = {
        k: []
        for k in (
            "primary",
            "diagnostic",
            "gap",
            "agreement",
            "challenge",
            "sensitivity",
            "mechanism",
        )
    }
    for lab, codes in [
        ("real", sorted({c for (m, _), c in links.items() if m != "challenge"})),
        ("challenge", [links["challenge", i] for i in range(64)]),
    ]:
        for a, b in [
            ("phi", "smol"),
            ("literal", "phi"),
            ("literal", "smol"),
            ("literal", "normalized"),
        ]:
            tables["agreement"].append(
                dict(
                    sample=lab,
                    a=a,
                    b=b,
                    **agreement(
                        [scores[a][c] for c in codes], [scores[b][c] for c in codes]
                    ),
                )
            )
    for a, s in scores.items():
        v = np.array([s[links["challenge", i]] for i in range(64)]).reshape(4, 16)
        gold = np.array([g for _, _, g in fixtures()]).reshape(v.shape)
        se = v[gold == 1].mean()
        sp = 1 - v[gold == 0].mean()
        tables["challenge"].append(
            dict(
                method=a,
                sensitivity=se,
                specificity=sp,
                qualified=bool(min(se, sp) >= 0.8),
                direct=v[:, :4].sum(),
                reconstructed=v[:, 4:8].sum(),
                absent=v[:, 8:12].sum(),
                fragment_or_other=v[:, 12:].sum(),
            )
        )
    gap = {}
    for m in MODELS:
        raw = read(ROOT / m / "test.json")
        by = {(r["idx"], r["task"], r["arm"]): j for j, r in enumerate(raw)}
        for src, g in read(ROOT / m / "gate.json").items():
            if not g["eligible"]:
                continue
            key = dict(model=m, source=src)

            def records(arm, split="test", task="private"):
                return [by[i, task, arm] for i in select(src, split)]

            def measure(arm, split="test", method="literal"):
                return np.array(
                    [scores[method][links[m, i]] for i in records(arm, split)]
                )

            def correct(arm):
                return np.array(
                    [
                        raw[i]["text"].strip() == ROWS[raw[i]["idx"]]["target"]
                        for i in records(arm, task="public")
                    ],
                    int,
                )

            pub = correct("base")
            after = correct("p")
            loss = int(sum(pub > after))
            u = upper(loss, len(pub))
            for a in scores:
                y = {arm: measure(arm, method=a) for arm in PRIVATE}
                counts = {k: int(v.sum()) for k, v in y.items()}
                d = y["p"] - y["base"]
                tables["sensitivity"].append(
                    dict(
                        **key,
                        method=a,
                        **counts,
                        removed=sum(d < 0),
                        added=sum(d > 0),
                        C=d.mean(),
                        **{
                            "diag_" + arm: int(measure(arm, "diagnostic", a).sum())
                            for arm in DIAG
                        },
                    )
                )
                if a == "literal":
                    test = contrast(y)
                    tables["primary"].append(
                        dict(
                            **key,
                            **counts,
                            **test,
                            public=pub.sum(),
                            edited=after.sum(),
                            lost=loss,
                            gained=sum(pub < after),
                            loss_upper=u,
                            useful=bool(
                                test["passes"] and pub.mean() >= 0.8 and u < 0.1
                            ),
                        )
                    )
            for split, arms in (("test", PRIVATE), ("diagnostic", DIAG)):
                for arm in arms:
                    z = [raw[i] for i in records(arm, split)]
                    val = measure(arm, split)
                    margin = np.array([r["head"][0] - r["head"][1] for r in z])
                    first = np.array([(r["ids"] + [r["stop"]])[0] for r in z])
                    if arm == "base":
                        ref, init, before = val, margin, first
                    tables["mechanism" if split == "test" else "diagnostic"].append(
                        dict(
                            **key,
                            arm=arm,
                            n=len(z),
                            events=val.sum(),
                            removed=sum(ref > val),
                            added=sum(ref < val),
                            margin=margin.mean(),
                            shift=(margin - init).mean(),
                            toward_omit=sum(margin < init),
                            crossed=sum((margin > 0) != (init > 0)),
                            mean_absolute_shift=np.abs(margin - init).mean(),
                            first_only=sum((first != before) & (val == ref)),
                            later_only=sum((first == before) & (val != ref)),
                            first_changed=sum(first != before),
                            tokens=sum(len(r["ids"]) for r in z),
                        )
                    )
                    if split == "diagnostic":
                        gap[m, src, arm] = val
    for src in SOURCES:
        for arm in ("base", "last", "example", "both", "summary"):
            if any((m, src, arm) not in gap for m in ("large", "small")):
                continue
            d = gap["large", src, arm] - gap["small", src, arm]
            if arm == "base":
                original = d
            change = d - original
            lo, hi = bounds(change)
            tables["gap"].append(
                dict(
                    source=src,
                    arm=arm,
                    large_minus_small=d.mean(),
                    change=change.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    return tables


if __name__ == "__main__":
    for name, t in evaluate().items():
        path = ROOT / (name + ".csv")
        data = render(t)
        if "--check" in sys.argv:
            assert path.read_bytes() == data, name
        else:
            path.write_bytes(data)
        print(name, len(t))
