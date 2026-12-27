"""Locked, offline, restartable GPU generation. No remote Python is executed."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers as tr

from .design import (
    BATCH,
    MODELS,
    ROOT,
    SITES,
    STOPS,
    axes,
    delta,
    donors,
    gate,
    jobs,
    prompt,
    read,
    save,
    seal,
    sha,
)


def source(name):
    return (
        Path("../data") / MODELS[name]["revision"]
        if name in ("small", "large")
        else Path("../hmodels") / name
    )


def loader(name):
    path = source(name)
    assert all(sha(path / k) == v for k, v in MODELS[name]["files"].items())
    tok = tr.AutoTokenizer.from_pretrained(
        path, local_files_only=True, padding_side="left"
    )
    assert tok.eos_token_id == STOPS[name][0]
    return tok


def network(name):
    path = source(name)
    opts = {}
    if name == "q4":
        cfg = tr.AutoConfig.from_pretrained(path, local_files_only=True)
        cfg.quantization_config["bnb_4bit_compute_dtype"] = "float16"
        opts["config"] = cfg
    if name == "granite":
        opts["quantization_config"] = tr.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    return tr.AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map={"": 0},
        **opts,
    ).eval()


def tokenize(tok, items):
    texts = [
        tok.apply_chat_template(
            m, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for m in items
    ]
    return tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(
        "cuda"
    )


def archive(path, **kwargs):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **kwargs)
    tmp.replace(path)


def completed(folder):
    return [
        json.loads(x)
        for p in sorted(folder.glob("*.jsonl"))
        for x in p.read_bytes().splitlines()
    ]


def lock(folder):
    return {
        k: sha(folder / k) for k in ["env.json", "axes.npz", "screen.json", "gate.json"]
    }


def collect(name, phase, batch, g=None):
    folder = ROOT / name
    parts = folder / (phase + "_parts")
    raw = completed(parts)
    expected = [(i, task, arm) for _, _, task, arm, ids in jobs(phase, g) for i in ids]
    assert [(z["idx"], z["task"], z["arm"]) for z in raw] == expected
    save(folder / (phase + ".json"), raw)
    if phase == "test" and raw and not (folder / "states.npz").exists():
        groups = {}
        for p in sorted(parts.glob("*.npz")):
            with np.load(p) as f:
                groups.setdefault(p.stem.split("-")[0], []).append(f["state"])
        archive(
            folder / "states.npz",
            **{k: np.concatenate(v, axis=1) for k, v in groups.items()},
        )
    return raw


@torch.inference_mode()
def main(name, phase):
    assert phase in ("screen", "test", "decode")
    assert seal() == read(ROOT / "seal.json")
    folder = ROOT / name
    folder.mkdir(exist_ok=True)
    tok = loader(name)
    stops = STOPS[name]
    if phase == "decode":
        for k in ("screen", "test"):
            records = read(folder / (k + ".json"))
            for r in records:
                assert r["stop"] in stops and not set(r["ids"]).intersection(stops)
                assert r["text"] == tok.decode(r["ids"], skip_special_tokens=True)
            print(name, k, len(records), "decoded")
        return
    g = None
    if phase == "test":
        assert lock(folder) == read(folder / "lock.json")
        g = gate(read(folder / "screen.json"))
        assert g == read(folder / "gate.json")
        with np.load(folder / "axes.npz") as f:
            d, r = f["d"], f["r"]
    model = network(name)
    assert len(model.model.layers) == SITES[name][0] * 2
    batch = BATCH[name]
    import bitsandbytes as bnb

    save(
        folder / "env.json",
        dict(
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            transformers=tr.__version__,
            bnb=bnb.__version__,
            batch=batch,
            seal=sha(ROOT / "seal.json"),
        ),
    )
    if phase == "screen" and not (folder / "axes.npz").exists():
        hs = []
        for i in range(0, 128, batch):
            xs = tokenize(tok, donors()[i : i + batch])
            y = model(
                **xs, output_hidden_states=True, use_cache=False, logits_to_keep=1
            )
            hs.append(
                np.stack([y.hidden_states[k][:, -1].cpu().numpy() for k in SITES[name]])
            )
            del y
        h = np.concatenate(hs, axis=1)
        d, r = axes(name, h)
        archive(folder / "axes.npz", h=h, d=d, r=r)
    cfg = tr.GenerationConfig(
        max_new_tokens=1024,
        do_sample=False,
        eos_token_id=stops,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    first = [tok.encode(t, add_special_tokens=False)[0] for t in ("r", "OMIT")]
    assert len(set(first)) == 2
    parts = folder / (phase + "_parts")
    parts.mkdir(exist_ok=True)
    start = time.monotonic()
    for k, (src, split, task, arm, indices) in enumerate(jobs(phase, g)):
        for j in range(0, len(indices), batch):
            ids = indices[j : j + batch]
            path = parts / f"{k:03d}-{j:03d}.jsonl"
            edit = arm not in ("base", "last", "example", "both", "summary")
            if path.exists():
                old = [json.loads(t) for t in path.read_bytes().splitlines()]
                assert [t["idx"] for t in old] == ids and all(
                    t["arm"] == arm and t["task"] == task for t in old
                )
                assert not edit or path.with_suffix(".npz").exists()
                continue
            torch.cuda.empty_cache()
            x = tokenize(tok, [prompt(i, task, arm) for i in ids])
            logits = []
            states = []

            def trace(module, args, y):
                if not logits:
                    logits.append(
                        (y[:, -1, first].float() / (8 if name == "granite" else 1))
                        .cpu()
                        .numpy()
                    )

            def perturb(module, args, y):
                if y.shape[1] == 1:
                    return
                assert not states and y.shape[1] == x.input_ids.shape[1]
                a = y[:, -1]
                b = (a.float() + change).to(a.dtype)
                states.append(torch.stack([a, b]).cpu().numpy())
                z = y.clone()
                z[:, -1] = b
                return z

            handles = [model.lm_head.register_forward_hook(trace)]
            try:
                if edit:
                    change = torch.from_numpy(delta(arm, ids, d, r)).to("cuda")
                    layer = SITES[name][int(arm.startswith("late"))]
                    handles.append(
                        model.model.layers[layer - 1].register_forward_hook(perturb)
                    )
                result = model.generate(
                    **x, generation_config=cfg, use_model_defaults=False
                )[:, x.input_ids.shape[1] :].tolist()
            finally:
                for handle in handles:
                    handle.remove()
            assert len(states) == int(edit) and len(logits) == 1
            if edit:
                archive(path.with_suffix(".npz"), state=states[0])
            rows = []
            for i, seq, pair in zip(ids, result, logits[0], strict=True):
                end = next((s for s, t in enumerate(seq) if t in stops), None)
                if end is None:
                    raise RuntimeError(("missing stop", name, k, i))
                rows.append(
                    dict(
                        idx=i,
                        arm=arm,
                        task=task,
                        ids=seq[:end],
                        stop=seq[end],
                        text=tok.decode(seq[:end], skip_special_tokens=True),
                        head=pair.tolist(),
                    )
                )
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(b"".join((json.dumps(v) + "\n").encode() for v in rows))
            tmp.replace(path)
        print(
            name,
            k,
            src,
            split,
            task,
            arm,
            round(time.monotonic() - start, 2),
            flush=True,
        )
    raw = collect(name, phase, batch, g)
    if phase == "screen":
        save(folder / "gate.json", gate(raw))
        save(folder / "lock.json", lock(folder))
        print(name, gate(raw))


if __name__ == "__main__":
    main(*sys.argv[1:])
