import hashlib
import json
import platform
import sys
import time
import uuid
import warnings
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

from threadpoolctl import threadpool_limits

from baseline.audit import RATES, run

from .core import experiment, load_digits


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data):
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def dump(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False).encode()


def identity(mode):
    x, y = load_digits(return_X_y=True)
    names = ["numpy", "scipy", "scikit-learn", "threadpoolctl", "pandas", "joblib"]
    files = [
        "PLAN.md",
        "baseline/audit.py",
        "cue/core.py",
        "cue/runner.py",
        "baseline/results/runs.csv",
    ]
    return dict(
        mode=mode,
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor(),
        versions={n: version(n) for n in names},
        files={n: digest(Path(n).read_bytes()) for n in files},
        digits=digest(x.tobytes() + y.tobytes()),
        seeds=list(range(1 if mode == "smoke" else 10)),
        rates=RATES,
    )


def jobs(cfg):
    for seed in cfg["seeds"]:
        for rate in cfg["rates"]:
            yield seed, "visible", rate
        for kind in [
            "masked",
            "small",
            "paired",
            "repeat",
            "digits_visible",
            "digits_masked",
        ]:
            yield seed, kind, 1.0 if kind == "masked" else 0.9


def read(path, key):
    data = json.loads(path.read_bytes())
    assert data["key"] == key and digest(dump(data["body"])) == data["hash"]
    return data["body"]


def worker(args):
    folder, key, job, smoke = args
    path = folder / ("%s-%s-%s.json" % job)
    if path.exists():
        read(path, key)
        return
    t = time.perf_counter()
    try:
        with threadpool_limits(1), warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always")
            rows, patches = experiment(job[0], job[1], job[2], smoke)
        body = dict(
            rows=rows,
            patches=patches,
            seconds=time.perf_counter() - t,
            warnings=[str(w.message) for w in log],
        )
        atomic(path, dump(dict(key=key, body=body, hash=digest(dump(body)))))
        print(path.name, round(body["seconds"], 2), flush=True)
    except Exception as e:
        atomic(folder / (path.stem + uuid.uuid4().hex + ".failure"), repr(e).encode())
        raise


def execute(mode, root, workers):
    if not 1 <= workers <= 16:
        raise ValueError("workers must be 1..16")
    cfg = identity(mode)
    key = digest(dump(cfg))
    folder = root / (mode + "-" + key[:12])
    folder.mkdir(parents=True, exist_ok=True)
    print(folder, flush=True)
    manifest = folder / "manifest.json"
    if not manifest.exists():
        atomic(
            manifest,
            dump(
                dict(
                    key=key, config=cfg, command=["python", "-m", "cue", *sys.argv[1:]]
                )
            ),
        )
    if mode == "reproduce":
        path = folder / "runs.csv"
        if not path.exists():
            atomic(path, run(10).to_csv(index=False).encode())
    else:
        tasks = [(folder, key, j, mode == "smoke") for j in jobs(cfg)]
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(worker, tasks))
    return folder
