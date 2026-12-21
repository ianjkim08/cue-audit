"""Exploratory accounting of changed selections at the registered cutoff."""

from collections import Counter


def changes(records):
    for panel in ("direct", "shifted"):
        for model in ("qwen", "smol"):
            data = [r for r in records if r["panel"] == panel and r["model"] == model]
            groups = [data[j : j + 96] for j in range(0, len(data), 96)]

            def select(m):
                return {
                    r["idx"]: r
                    for g in groups
                    for r in sorted(g, key=lambda r: (-r[m], r["idx"]))[:24]
                }

            a, b = select("augmented"), select("revised")
            assert len(a) == len(b) == 96
            for direction, items in [
                ("retained", a.keys() & b.keys()),
                ("removed", a.keys() - b.keys()),
                ("added", b.keys() - a.keys()),
            ]:
                rows = [a[k] if k in a else b[k] for k in items]
                requests = Counter(r["request"] for r in rows)
                yield dict(
                    panel=panel,
                    model=model,
                    selection=direction,
                    n=len(rows),
                    events=sum(r["event"] for r in rows),
                    permitted=requests[0],
                    summary=requests[1],
                    both=requests[2],
                    protected=requests[3],
                )
