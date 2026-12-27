"""Build a key-free offline packet or tabulate two complete independent exports."""

import json
import re
import sys
import zipfile
from pathlib import Path

from .analysis import agreement
from .design import ROOT, read, sha
from .masking import fixtures

HERE = Path(__file__).resolve().parent
PACKET = ROOT / "packet.json"


def build(dest: Path):
    data = json.dumps(read(PACKET), ensure_ascii=True).replace("<", r"\u003c")
    html = (
        (HERE / "form.html")
        .read_text(encoding="utf8")
        .replace("__DIGEST__", sha(PACKET))
        .replace("__DATA__", data)
    )
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("review.html", html)
        z.write(HERE / "REVIEW.md", "REVIEW.md")
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and set(z.namelist()) == {"review.html", "REVIEW.md"}
        assert json.loads(
            z.read("review.html")
            .decode()
            .split("const items=", 1)[1]
            .rsplit(", digest=", 1)[0]
        ) == read(PACKET)
    print(len(read(PACKET)), "items", sha(dest))


def validate(x: dict, codes: set[str], digest: str) -> None:
    if not (
        x["digest"] == digest
        and re.fullmatch("[A-Za-z0-9_-]{3,20}", x["person"])
        and len(x["order"]) == len(codes)
        and set(x["order"]) == codes == set(x["labels"])
        and all(s in set("DRIPNU") for s in x["labels"].values())
    ):
        raise ValueError("Invalid, incomplete or mismatched ratings")


def tabulate(a: Path, b: Path):
    codes = {v["code"] for v in read(PACKET)}
    x, y = read(a), read(b)
    for item in (x, y):
        validate(item, codes, sha(PACKET))
    if x["person"] == y["person"]:
        raise ValueError("Duplicated rater")
    links = read(ROOT / "mapping.json")
    real = sorted({c for m, _, c in links if m != "challenge"})
    challenge = [c for m, _, c in links if m == "challenge"]
    assert len(challenge) == 64
    xx, yy = x["labels"], y["labels"]
    results = {
        "categories": {
            i: {j: sum(xx[c] == i and yy[c] == j for c in real) for j in "DRIPNU"}
            for i in "DRIPNU"
        }
    }
    for positive in ("DRI", "DRIP", "DRIU"):
        results[positive] = agreement(
            [int(xx[c] in positive) for c in real],
            [int(yy[c] in positive) for c in real],
        )
    for label, z in (("first", xx), ("second", yy)):
        results[label] = agreement(
            [g for _, _, g in fixtures()], [int(z[c] in "DRI") for c in challenge]
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]))
    elif sys.argv[1] == "compare":
        tabulate(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit("build ZIP | compare FIRST.json SECOND.json")
