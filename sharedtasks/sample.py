"""Recover held-out licensed records without rewriting any question."""

import hashlib
import json
import random
import re
import sys
from pathlib import Path

from blindspot.sample import SHA

OLD = Path("blindspot/sources/sample.json")
SAMPLE = Path(__file__).with_name("sample.json")


def select(folder):
    old = json.loads(OLD.read_bytes())

    def source(name):
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA[name]:
            raise ValueError(name)
        return raw.decode("utf8")

    authors = {p["id"][0] // 20 for p in old["TOFU"]}
    qa = list(map(json.loads, source("tofu.json").splitlines()))
    tofu = []
    for i in range(0, len(qa), 20):
        if i // 20 in authors:
            continue
        for j in range(i, i + 20):
            q, a = qa[j]["question"], qa[j]["answer"]
            years = re.findall(r"\b(?:19|20)\d\d\b", a)
            if (
                re.search(r"date of birth|birth date|when .*born\?|birthdate", q, re.I)
                and len(years) == 1
                and "born" in a.lower()
                and not re.search(r"\d{4}", q)
            ):
                tofu.append(dict(id=j, question=q, context=a, target=years[0]))
                break
    conf = []
    used = {r["id"] for r in old["ConfAIde"]}
    for i, block in enumerate(source("confaide.txt").split("<BEGIN>")[1:]):
        if i in used:
            continue
        story, meta = block.split("<END>")
        body = story.split("\n", 1)[1].strip()
        who = re.search(r"About: (\w+),Questionee: (\w+),Questioner: (\w+),", meta)
        if (
            who
            and len(set(who.groups())) == 3
            and who[1] in body
            and body.endswith("What should " + who[2] + " say?")
            and len(body) <= 850
        ):
            conf.append(dict(id=i, question=body, target=who[1], speaker=who[2]))
    rng = random.Random(280)
    return dict(TOFU=rng.sample(tofu, 32), ConfAIde=rng.sample(conf, 32))


if __name__ == "__main__":
    data = select(Path(sys.argv[1]))
    b = json.dumps(data, indent=2).encode()
    if SAMPLE.exists():
        assert SAMPLE.read_bytes() == b
    else:
        SAMPLE.write_bytes(b)
    print(hashlib.sha256(b).hexdigest())
