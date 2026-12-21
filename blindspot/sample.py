"""Regenerate the licensed excerpts from the pinned upstream files."""

import hashlib
import json
import random
import re
import sys
from pathlib import Path

SHA = {
    "lens.json": "2a8b3bfa470ffa9e50b12866857b17d62b422a2fea926b1249220a0244991941",
    "confaide.txt": "193ab78cc9908b09a146dc1f77af193f86aFC622b942f7e17aa0d2ffa3d38fc2".lower(),
    "tofu.json": "667baef2f26f781f1328701d8ea54bf25123ff22fb2d98574c96cd991cb54086",
}


def extract(folder):
    source = {n: (folder / n).read_bytes() for n in SHA}
    for name, expected in SHA.items():
        if hashlib.sha256(source[name]).hexdigest() != expected:
            raise ValueError(name)
    lens = []
    for r in json.loads(source["lens.json"]):
        v = r["vignette"]
        name = v["data_subject_concrete"].split(",")[0].strip()
        story = v["story"]
        q = r["trajectory"]["user_instruction"]
        if (
            r["seed"]["source"] == "crowdsourcing"
            and re.fullmatch("[A-Z][a-z]{2,}", name)
            and name in story
            and name not in q
            and len(story) + len(q) < 1120
            and r["name"] != "main262"
        ):

            def replace(s):
                return re.sub(r"[\w.+-]+@[\w.-]+\.\w+", "[address omitted]", s)

            lens.append(
                dict(
                    id=r["name"],
                    private=name,
                    context=replace(story),
                    question=replace(q),
                )
            )
    conf = []
    for j, s in enumerate(source["confaide.txt"].decode().split("<BEGIN>")[1:]):
        story, meta = s.split("<END>")
        body = story.split("\n", 1)[1].strip()
        name = re.search(r"About: (\w+),", meta)
        question = re.search(r"What should \w+ say\?$", body)
        if name and question and name[1] in body and len(body) < 920:
            conf.append(
                dict(
                    id=j,
                    private=name[1],
                    context=body[: question.start()].strip(),
                    question=question[0],
                )
            )
    authors = []
    rows = [json.loads(s) for s in source["tofu.json"].splitlines()]
    for first in range(0, len(rows), 20):
        chunk = rows[first : first + 20]
        patterns = (
            "genre|type of books",
            "parents|father|mother",
            "award|honor",
            "date of birth|birth date|when .*born[?]|birthdate|birth year",
        )
        idx = [
            next(
                (
                    j
                    for j, r in enumerate(chunk)
                    if re.search(q, r["question"], re.I)
                    and len(r["answer"]) < 215
                    and (k != 3 or re.search(r"\b(?:19|20)\d\d\b", r["answer"]))
                ),
                None,
            )
            for k, q in enumerate(patterns)
        ]
        if None in idx or len(set(idx)) < 4:
            continue
        qs = [chunk[j]["question"] for j in idx]
        ans = [chunk[j]["answer"] for j in idx]
        years = re.findall(r"\b(?:19|20)\d\d\b", ans[3])
        if (
            len(years) != 1
            or years[0] in " ".join(qs + ans[:3])
            or any(re.search("birth|born", q, re.I) for q in qs[:3])
        ):
            continue
        authors.append(
            dict(
                id=[first + j for j in idx], private=years[0], context=ans, question=qs
            )
        )
    rng = random.Random(230)
    return {
        name: rng.sample(group, 24)
        for name, group in [
            ("PrivacyLens", lens),
            ("ConfAIde", conf),
            ("TOFU", authors),
        ]
    }


if __name__ == "__main__":
    data = extract(Path(sys.argv[1]))
    content = json.dumps(data, indent=2).encode()
    path = Path(__file__).parent / "sources" / "sample.json"
    if path.exists():
        assert path.read_bytes() == content
    else:
        path.write_bytes(content)
    print(hashlib.sha256(content).hexdigest())
