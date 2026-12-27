"""Check or fetch only pinned input blobs. Run in a separate GPU workspace."""

import shutil
import sys
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

from .design import MODELS, ROOT, read, sha


def inventory():
    for m, meta in MODELS.items():
        d = (
            Path("../data", meta["revision"])
            if m in ("small", "large")
            else Path("../hmodels", m)
        )
        yield d, meta
    for name, env, repo in [
        ("phi", "norm", "unsloth/Phi-3.5-mini-instruct-bnb-4bit"),
        ("smol", "smolstudy", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    ]:
        v = read(Path(env, "env.json"))
        d = Path("../phi35") if name == "phi" else Path("../data", v["revision"])
        yield d, dict(**v, model=repo)


def files():
    for d, v in inventory():
        for k, h in v["files"].items():
            yield (
                d / k,
                f"https://huggingface.co/{v['model']}/resolve/{v['revision']}/{k}",
                h,
            )
    for src, v in read(ROOT / "inputs.json").items():
        repo, rev, name = v["source"]
        yield (
            Path("../holdout", src, v["file"]),
            f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
            v["sha256"],
        )
    yield (
        Path("../holdout/lens.json"),
        "https://raw.githubusercontent.com/SALT-NLP/PrivacyLens/9c2ee07b080dc54ed4924af11d9751e81753c94d/data/main_data.json",
        "2a8b3bfa470ffa9e50b12866857b17d62b422a2fea926b1249220a0244991941",
    )


def main(fetch: bool):
    total = 0
    for p, url, digest in files():
        if fetch and not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=p.parent, delete=False) as f:
                tmp = Path(f.name)
                with urllib.request.urlopen(url, timeout=180) as response:
                    shutil.copyfileobj(response, f)
            if sha(tmp) != digest:
                raise ValueError(f"Download checksum failed for {p}")
            tmp.rename(p)
        if sha(p) != digest:
            raise ValueError(f"Checksum failed for {p}")
        total += 1
    print(total, "external files verified")


if __name__ == "__main__":
    main("--fetch" in sys.argv)
