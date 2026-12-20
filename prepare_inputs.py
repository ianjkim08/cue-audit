"""Fetch the pinned transfer inputs on request, or check an existing local copy."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def sources(root, replication=False, matched=False, calibration=False):
    if calibration:
        info = json.loads(
            (Path(__file__).parent / "calibrated/manifest.json").read_bytes()
        )
        revision = info["revision"]
        for split, sha in info["fever"].items():
            yield (
                root / f"fever-{split}.jsonl",
                f"datasets/copenlu/fever_gold_evidence/resolve/{revision}/{split}.jsonl",
                sha,
            )
        matched = True
    if matched:
        cfg = json.loads((Path(__file__).parent / "matched/manifest.json").read_bytes())
        yield (
            root / "xnli-en.parquet",
            "datasets/facebook/xnli/resolve/b8dd5d7af51114dbda02c0e3f6133f332186418e/en/test-00000-of-00001.parquet",
            cfg["xnli"],
        )
        replication = True
    if replication:
        pinned = json.loads(
            (Path(__file__).parent / "replication/bert.json").read_bytes()
        )
        revision = pinned["revision"]
        for item, sha in pinned["files"].items():
            yield (
                root / revision / item,
                f"typeform/distilbert-base-uncased-mnli/resolve/{revision}/{item}",
                sha,
            )
        yield (
            root / "SICK.zip",
            "https://zenodo.org/records/2787612/files/SICK.zip?download=1",
            pinned["archive"],
        )
    manifest = Path(__file__).parent / "competent/states-749d065c6836/manifest.json"
    config = json.loads(manifest.read_bytes())["config"]
    rev = config["revision"]
    for name, digest in config["models"].items():
        yield (
            root / rev / name,
            f"cross-encoder/nli-distilroberta-base/resolve/{rev}/{name}",
            digest,
        )
    for stem, digest in config["inputs"].items():
        if stem.startswith("snli"):
            repo = "stanfordnlp/snli/resolve/cdb5c3d5eed6ead6e5a341c8e56e669bb666725b/plain_text"
            split = stem.partition("-")[2] or "train"
        elif stem.startswith("test_r"):
            repo = "facebook/anli/resolve/8e4813d81f46d313dac7892e1c28076917cfcdf9/plain_text"
            split = stem
        else:
            repo = "nyu-mll/multi_nli/resolve/da70db2af9d09693783c3320c4249840212ee221/data"
            split = "validation_matched" if stem == "mnli" else "validation_mismatched"
        yield (
            root / (stem + ".parquet"),
            f"datasets/{repo}/{split}-00000-of-00001.parquet",
            digest,
        )


def check(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--replication", action="store_true")
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--calibration", action="store_true")
    args = parser.parse_args()
    for path, source, digest in sources(
        args.root, args.replication, args.matched, args.calibration
    ):
        if args.download and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
                with urlopen(
                    source
                    if source.startswith("https://zenodo.org/")
                    else "https://huggingface.co/" + source,
                    timeout=120,
                ) as response:
                    while chunk := response.read(1024 * 1024):
                        tmp.write(chunk)
                tmp.close()
                check(Path(tmp.name), digest)
                Path(tmp.name).replace(path)
        check(path, digest)
        print("Verified", path.name)
