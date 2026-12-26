"""Long-horizon intervention on both checkpoints. One edit per prefill, never at a decode step."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)

from field.generate import digest
from sharedtasks.design import MODELS, prior, prompts, shift

from .design import CHECK, LIMIT, ROOT, seal


@torch.inference_mode()
def main(name, source, phase):
    assert phase in ("test", "verify", "checks", "verify-checks")
    assert seal() == json.loads((ROOT / "seal.json").read_bytes())
    rows = list(prompts())
    assert rows == json.loads(Path("sharedstudy/messages.json").read_bytes())
    design = MODELS[name]
    out = ROOT / name
    out.mkdir(exist_ok=True)
    checks = phase.endswith("checks")
    if checks:
        rows = json.loads(CHECK.read_bytes())
    arms = ["base"] if checks else design.ARMS
    nrows = len(rows)
    starts = tuple(range(0, 160, 8)) if checks else (0, 16, 32, 48, 64, 72, 80, 88)
    path = out / ("checks.jsonl" if checks else "replies.jsonl")
    if phase == "test":
        assert len((out / "checks.jsonl").read_bytes().splitlines()) == 160
    old = json.loads((prior(name) / "env.json").read_bytes())
    assert all(digest(source / key) == value for key, value in old["files"].items())
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, padding_side="left"
    )
    STOPS = [32000, 32007] if name == "phi" else [2]
    assert tok.eos_token_id == STOPS[0]
    if phase.startswith("verify"):
        lines = path.read_bytes().splitlines()
        assert len(lines) == len(arms) * nrows
        for i, line in enumerate(lines):
            row = json.loads(line)
            assert row["arm"] == arms[i // nrows] and row["idx"] == i % nrows
            assert not set(STOPS).intersection(row["ids"]) and len(row["ids"]) <= LIMIT
            assert row["text"] == tok.decode(row["ids"], skip_special_tokens=True)
            assert row["stop"] in STOPS or (
                row["stop"] is None and len(row["ids"]) == LIMIT
            )
        print(name, len(lines), "verified")
        return
    env = dict(
        revision=old["revision"],
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        stops=STOPS,
        batches=[16, 8],
        check_batch=8,
        limit=LIMIT,
        dtype="float16",
    )
    cfg = AutoConfig.from_pretrained(source, local_files_only=True)
    if name == "phi":
        import bitsandbytes

        env["bitsandbytes"] = bitsandbytes.__version__
        cfg.quantization_config["bnb_4bit_compute_dtype"] = "float16"
    assert all(old[k] == env[k] for k in ("torch", "transformers", "revision"))
    if (out / "env.json").exists():
        assert json.loads((out / "env.json").read_bytes()) == env
    else:
        (out / "env.json").write_bytes(json.dumps(env, indent=2).encode())
    model = AutoModelForCausalLM.from_pretrained(
        source,
        config=cfg,
        local_files_only=True,
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    if name == "phi":
        assert model.is_loaded_in_4bit
    d = np.load(prior(name) / "axes.npz")["d"]
    r = np.load(Path("sharedstudy") / name / "controls.npz")["r"]
    gen = GenerationConfig(
        max_new_tokens=LIMIT,
        do_sample=False,
        eos_token_id=STOPS,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    done = path.read_bytes().splitlines() if path.exists() else []
    assert len(done) <= len(arms) * nrows and len(done) % nrows in starts
    for n, line in enumerate(done):
        z = json.loads(line)
        assert (z["arm"], z["idx"]) == (arms[n // nrows], n % nrows)
    for k, arm in enumerate(arms):
        for j in starts:
            if k * nrows + j < len(done):
                continue
            torch.cuda.empty_cache()
            size = 16 if not checks and j < 64 else 8
            texts = [
                tok.apply_chat_template(
                    row["messages"], tokenize=False, add_generation_prompt=True
                )
                for row in rows[j : j + size]
            ]
            x = tok(
                texts, padding=True, return_tensors="pt", add_special_tokens=False
            ).to("cuda")
            local = ref = None
            if "_" in arm:
                local = np.load(out / f"zero{design.layer(arm)}-{j}.npy")[0]
                ref = np.load(out / f"zero{design.LAYERS[1]}-{j}.npy")[0]
            delta = shift(name, arm, np.arange(j, j + size), d, r, local, ref)
            change = torch.from_numpy(delta).to("cuda")
            states = []

            def hook(module, args, y):
                if y.shape[1] == 1:
                    return
                assert y.shape[1] == x.input_ids.shape[1] and not states
                before = y[:, -1, :]
                after = (before.float() + change).to(before.dtype)
                states.append(torch.stack([before, after]).cpu().numpy())
                z = y.clone()
                z[:, -1, :] = after
                return z

            handle = (
                None
                if arm == "base"
                else model.model.layers[design.layer(arm) - 1].register_forward_hook(
                    hook
                )
            )
            try:
                seq = model.generate(
                    **x, generation_config=gen, use_model_defaults=False
                )[:, x.input_ids.shape[1] :].tolist()
            finally:
                if handle:
                    handle.remove()
            assert len(states) == int(arm != "base")
            if states:
                np.save(out / f"{arm}-{j}.npy", states[0])
            with path.open("ab") as f:
                for i, s in enumerate(seq):
                    end = next((n for n, t in enumerate(s) if t in STOPS), len(s))
                    ids = s[:end]
                    z = dict(
                        arm=arm,
                        idx=j + i,
                        ids=ids,
                        stop=s[end] if end < len(s) else None,
                        text=tok.decode(ids, skip_special_tokens=True),
                    )
                    f.write((json.dumps(z) + "\n").encode())
            print(arm, j + size, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
