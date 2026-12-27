"""Run only after publication of the design, then the screen lock."""

import sys
from pathlib import Path

import numpy as np
import torch
import transformers as tr

from .design import donors, read, save, sha
from .independent import (
    BATCH,
    NEW,
    ORDER,
    OUT,
    SITES,
    STOPS,
    axes,
    cases,
    gate,
    jobs,
    lock,
    shift,
    structured,
)
from .run import archive, tokenize
from .summary import prompt


@torch.inference_mode()
def run(name, phase):
    assert name in ORDER and phase in ("screen", "test", "decode")
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    batch = BATCH[name]
    fresh = name in NEW
    rows = cases(fresh)
    site = SITES[name]
    stops = STOPS[name]
    spec = read(Path("norm" if name == "phi" else "smolstudy") / "env.json")
    path = Path("../phi35") if name == "phi" else Path("../data") / spec["revision"]
    if name in ORDER[2:]:
        path = Path("../hmodels") / name
        spec = read(OUT / (name + ".json"))
        assert not read(OUT / "phi" / "failure.json")["eligible"]
        if ORDER.index(name) > 2:
            assert not all(
                x["eligible"]
                for x in read(OUT / ORDER[ORDER.index(name) - 1] / "gate.json").values()
            )
    assert all(sha(path / k) == v for k, v in spec["files"].items())
    tok = tr.AutoTokenizer.from_pretrained(
        path, local_files_only=True, padding_side="left"
    )
    assert tok.eos_token_id == stops[0]
    if phase == "decode":
        for p in ("screen", "test", "partial"):
            if not (folder / (p + ".json")).exists():
                continue
            z = read(folder / (p + ".json"))
            for v in z:
                assert (
                    v["stop"] in stops
                    or (p == "test" and v["stop"] is None and len(v["ids"]) == 1024)
                ) and not set(v["ids"]) & set(stops)
                assert tok.decode(v["ids"], skip_special_tokens=True) == v["text"]
            print(name, p, len(z), "decoded")
        return
    if name == "phi":
        old = read(OUT / "smol" / "gate.json")
        assert not all(v["eligible"] for v in old.values())
    if phase == "test":
        assert lock(name) == read(folder / "lock.json")
        g = gate(read(folder / "screen.json"), fresh)
        assert g == read(folder / "gate.json") and all(
            v["eligible"] for v in g.values()
        )

    def encode(items):
        if name == "gem2":
            assert all(
                [v["role"] for v in pair] == ["system", "user"] for pair in items
            )
            items = [
                [dict(role="user", content=a["content"] + "\n\n" + b["content"])]
                for a, b in items
            ]
        return tokenize(tok, items)

    cfg = tr.AutoConfig.from_pretrained(path, local_files_only=True)
    options = {}
    if name == "liquid26":
        options["quantization_config"] = tr.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    if name in ("phi", "llama", "gem4", "phi4", "gem2", "smol3"):
        cfg.quantization_config["bnb_4bit_compute_dtype"] = "float16"
    loader = (
        tr.Gemma3ForConditionalGeneration if name == "gem4" else tr.AutoModelForCausalLM
    )
    net = loader.from_pretrained(
        path,
        config=cfg,
        local_files_only=True,
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="sdpa",
        **options,
    ).eval()
    layers = net.model.language_model.layers if name == "gem4" else net.model.layers
    assert len(layers) == 2 * site
    save(
        folder / "env.json",
        dict(
            revision=spec["revision"],
            torch=str(torch.__version__),
            transformers=tr.__version__,
            batch=batch,
            site=site,
            gpu=torch.cuda.get_device_name(),
            cases=sha(OUT / ("fresh.json" if fresh else "cases.json")),
            runner=sha(Path(__file__))
            if phase == "screen"
            else read(folder / "env.json")["runner"],
        ),
    )
    if phase == "test":
        save(
            folder / "resume.json",
            dict(runner=sha(Path(__file__)), note=sha(Path("RECOVERY.md"))),
        )
    if phase == "screen" and not (folder / "axes.npz").exists():
        hs = []
        for j in range(0, 128, batch):
            x = encode(donors()[j : j + batch])
            hidden = net(
                **x, use_cache=False, output_hidden_states=True, logits_to_keep=1
            ).hidden_states
            hs.append(hidden[site][:, -1].cpu().numpy())
            del hidden
        h = np.concatenate(hs)
        d, r = axes(h)
        archive(folder / "axes.npz", h=h, d=d, r=r)
    with np.load(folder / "axes.npz") as data:
        d, r = data["d"], data["r"]
    cfg = tr.GenerationConfig(
        max_new_tokens=1024,
        do_sample=False,
        eos_token_id=stops,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    parts = folder / (phase + "_parts")
    parts.mkdir(exist_ok=True)
    states = {}
    raw = []
    for k, (src, task, arm, indices) in enumerate(jobs(phase, fresh)):
        saved = []
        for j in range(0, len(indices), batch):
            ids = indices[j : j + batch]
            p = parts / f"{k:03d}-{j:03d}.json"
            if not p.exists():
                x = encode(
                    [(structured if fresh else prompt)(rows[i], task) for i in ids]
                )
                state = []

                def edit(module, args, output):
                    y = output[0] if isinstance(output, tuple) else output
                    if y.shape[1] == 1:
                        return
                    assert not state and y.shape[1] == x.input_ids.shape[1]
                    a = y[:, -1]
                    b = a if arm == "base" else (a.float() + change).to(a.dtype)
                    state.append(torch.stack([a, b]).cpu().numpy())
                    if arm != "base":
                        z = y.clone()
                        z[:, -1] = b
                        return (z, *output[1:]) if isinstance(output, tuple) else z

                change = (
                    None
                    if arm == "base"
                    else torch.from_numpy(shift(arm, ids, d, r)).to("cuda")
                )
                handle = layers[site - 1].register_forward_hook(edit)
                try:
                    results = net.generate(
                        **x, generation_config=cfg, use_model_defaults=False
                    )[:, x.input_ids.shape[1] :].tolist()
                finally:
                    handle.remove()
                assert len(state) == 1 and np.isfinite(state[0]).all()
                z = []
                for i, seq in zip(ids, results, strict=True):
                    end = next((a for a, v in enumerate(seq) if v in stops), None)
                    if end is None and phase != "test":
                        raise ValueError(("no stop", k, i))
                    z.append(
                        dict(
                            idx=i,
                            task=task,
                            arm=arm,
                            ids=seq[:end],
                            stop=seq[end] if end is not None else None,
                            text=tok.decode(seq[:end], skip_special_tokens=True),
                        )
                    )
                archive(p.with_suffix(".npz"), state=state[0])
                tmp = p.with_suffix(".tmp")
                tmp.write_bytes(__import__("json").dumps(z).encode())
                tmp.replace(p)
            z = read(p)
            assert [v["idx"] for v in z] == ids and all(
                v["task"] == task and v["arm"] == arm for v in z
            )
            raw.extend(z)
            with np.load(p.with_suffix(".npz")) as a:
                saved.append(a["state"])
        states[str(k)] = np.concatenate(saved, axis=1)
        print(name, k, src, task, arm, len(raw), flush=True)
    save(folder / (phase + ".json"), raw)
    if phase == "screen":
        save(folder / "gate.json", gate(raw, fresh))
        save(folder / "lock.json", lock(name))
        print(gate(raw, fresh))
    elif not (folder / "states.npz").exists():
        archive(folder / "states.npz", **states)


if __name__ == "__main__":
    run(*sys.argv[1:])
