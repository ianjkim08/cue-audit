"""Offline screened inference with a single intervention per prefill."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from steer.design import donors

from .design import (
    LIMIT,
    MODELS,
    ROOT,
    axes,
    checks,
    digest,
    eligibility,
    lines,
    load,
    save,
    seal,
    selected,
    shift,
    site,
    sites,
    stops,
)
from .design import arms as conditions


def validate(z, tok, STOPS):
    assert len(z["ids"]) < LIMIT and z["stop"] in STOPS
    assert not set(z["ids"]).intersection(STOPS)
    assert z["text"] == tok.decode(z["ids"], skip_special_tokens=True)


@torch.inference_mode()
def main(name, phase):
    assert phase in ("screen", "prepare", "test", "verify")
    assert seal() == load(ROOT / "seal.json")
    STOPS, SITES, ARMS = stops(name), sites(name), conditions(name)
    spec = MODELS[name]
    source = Path("../phi35") if name == "phi" else Path("../data") / spec["revision"]
    assert all(digest(source / k) == v for k, v in spec["files"].items())
    out = ROOT / name
    out.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, padding_side="left"
    )
    screen = out / "screen.jsonl"
    if phase == "verify":
        for file in [screen, out / "replies.jsonl"]:
            if not file.exists():
                continue
            rows = lines(file)
            for z in rows:
                validate(z, tok, STOPS)
            print(name, file.name, len(rows), "verified")
        return
    batch = 8 if name == "small" else 4
    save(
        out / "env.json",
        dict(
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            gpu=torch.cuda.get_device_name(),
            batch=batch,
        ),
    )
    extra = {}
    if name == "phi":
        cfg = transformers.AutoConfig.from_pretrained(source, local_files_only=True)
        cfg.quantization_config["bnb_4bit_compute_dtype"] = "float16"
        extra["config"] = cfg
    model = AutoModelForCausalLM.from_pretrained(
        source,
        local_files_only=True,
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="sdpa",
        **extra,
    ).eval()
    assert tok.eos_token_id == STOPS[0] and len(model.model.layers) == 2 * SITES[1]

    def encode(messages):
        text = [
            tok.apply_chat_template(
                m, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for m in messages
        ]
        return tok(
            text, padding=True, return_tensors="pt", add_special_tokens=False
        ).to("cuda")

    if phase != "screen":
        gate = eligibility(name, lines(screen))
        assert gate == load(out / "gate.json") and selected(gate)
    if phase == "prepare":
        assert not (out / "replies.jsonl").exists()
        data = list(donors())
        arrays = []
        for j in range(0, 64, batch):
            x = encode(data[j : j + batch])
            y = model(**x, use_cache=False, output_hidden_states=True, logits_to_keep=1)
            arrays.append(
                np.stack([y.hidden_states[t][:, -1].cpu().numpy() for t in SITES])
            )
            del y
        h = np.concatenate(arrays, axis=1)
        d, r = axes(name, h)
        with (out / "axes.npz").open("xb") as f:
            np.savez_compressed(f, h=h, d=d, r=r)
        save(
            out / "lock.json",
            {
                p: digest(out / p)
                for p in ["axes.npz", "screen.jsonl", "gate.json", "env.json"]
            },
        )
        print(name, "frozen")
        return
    if phase == "test":
        assert all(digest(out / k) == v for k, v in load(out / "lock.json").items())
        with np.load(out / "axes.npz") as z:
            d, r = z["d"], z["r"]
        arms, rows, path = ARMS, selected(gate), out / "replies.jsonl"
    else:
        arms, rows, path = (
            ["check"],
            [dict(p, idx=i) for i, p in enumerate(checks())],
            screen,
        )
    config = GenerationConfig(
        max_new_tokens=LIMIT,
        do_sample=False,
        eos_token_id=STOPS,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    done = lines(path) if path.exists() else []
    assert len(done) % batch == 0 and len(done) <= len(rows) * len(arms)
    for i, z in enumerate(done):
        assert (z["idx"], z["arm"]) == (
            rows[i % len(rows)]["idx"],
            arms[i // len(rows)],
        )
        validate(z, tok, STOPS)
    for k, arm in enumerate(arms):
        for j in range(0, len(rows), batch):
            if k * len(rows) + j < len(done):
                continue
            torch.cuda.empty_cache()
            part = rows[j : j + batch]
            x = encode([p["messages"] for p in part])
            states = []
            handle = None
            if arm not in ("base", "check"):
                local = ref = None
                if "_" in arm:
                    local = np.load(out / f"zero{site(arm)}-{j}.npy")[0]
                    ref = np.load(out / f"zero{SITES[1]}-{j}.npy")[0]
                delta = shift(
                    name, arm, np.array([p["record"] for p in part]), d, r, local, ref
                )
                change = torch.from_numpy(delta).to("cuda")

                def hook(module, args, y):
                    if y.shape[1] == 1:
                        return
                    assert not states and y.shape[1] == x.input_ids.shape[1]
                    a = y[:, -1, :]
                    b = (a.float() + change).to(a.dtype)
                    states.append(torch.stack([a, b]).cpu().numpy())
                    z = y.clone()
                    z[:, -1, :] = b
                    return z

                handle = model.model.layers[site(arm) - 1].register_forward_hook(hook)
            try:
                seq = model.generate(
                    **x, generation_config=config, use_model_defaults=False
                )[:, x.input_ids.shape[1] :].tolist()
            finally:
                if handle:
                    handle.remove()
            assert len(states) == int(handle is not None)
            if states:
                np.save(out / f"{arm}-{j}.npy", states[0])
            result = []
            for p, s in zip(part, seq, strict=True):
                end = next((i for i, t in enumerate(s) if t in STOPS), None)
                if end is None:
                    raise RuntimeError(("missing stop", name, arm, p["idx"]))
                ids = s[:end]
                result.append(
                    dict(
                        idx=p["idx"],
                        arm=arm,
                        ids=ids,
                        stop=s[end],
                        text=tok.decode(ids, skip_special_tokens=True),
                    )
                )
            with path.open("ab") as f:
                f.write(b"".join((json.dumps(z) + "\n").encode() for z in result))
            print(name, arm, j + batch, flush=True)
    if phase == "screen":
        report = eligibility(name, lines(screen))
        save(out / "gate.json", report)
        print(report)


if __name__ == "__main__":
    main(*sys.argv[1:])
