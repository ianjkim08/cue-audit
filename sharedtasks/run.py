"""Offline SmolLM2 intervention. One edit per prefill, never at a decode step."""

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
from sharedtasks.design import MODELS, ROOT, prior, prompts, seal, shift


@torch.inference_mode()
def main(name, source, phase):
    assert phase in ("test", "verify")
    assert seal() == json.loads((ROOT / "seal.json").read_bytes())
    rows = list(prompts())
    assert rows == json.loads((ROOT / "messages.json").read_bytes())
    design = MODELS[name]
    out = ROOT / name
    path = out / "replies.jsonl"
    old = json.loads((prior(name) / "env.json").read_bytes())
    assert all(digest(source / key) == value for key, value in old["files"].items())
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, padding_side="left"
    )
    STOPS = [32000, 32007] if name == "phi" else [2]
    assert tok.eos_token_id == STOPS[0]
    if phase == "verify":
        lines = path.read_bytes().splitlines()
        assert len(lines) == 3264
        for i, line in enumerate(lines):
            row = json.loads(line)
            assert row["arm"] == design.ARMS[i // 96] and row["idx"] == i % 96
            assert not set(STOPS).intersection(row["ids"]) and len(row["ids"]) <= 12
            assert row["text"] == tok.decode(row["ids"], skip_special_tokens=True)
            assert row["stop"] in STOPS or (
                row["stop"] is None and len(row["ids"]) == 12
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
        dtype="float16",
    )
    cfg = AutoConfig.from_pretrained(source, local_files_only=True)
    if name == "phi":
        import bitsandbytes

        env["bitsandbytes"] = bitsandbytes.__version__
        cfg.quantization_config["bnb_4bit_compute_dtype"] = "float16"
    assert all(old[k] == env[k] for k in ("torch", "transformers", "revision"))
    if path.exists():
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
    r = np.load(out / "controls.npz")["r"]
    gen = GenerationConfig(
        max_new_tokens=12,
        do_sample=False,
        eos_token_id=STOPS,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    done = path.read_bytes().splitlines() if path.exists() else []
    assert len(done) <= 3264 and len(done) % 96 in (0, 16, 32, 48, 64, 72, 80, 88)
    for n, line in enumerate(done):
        z = json.loads(line)
        assert (z["arm"], z["idx"]) == (design.ARMS[n // 96], n % 96)
    for k, arm in enumerate(design.ARMS):
        for j in (0, 16, 32, 48, 64, 72, 80, 88):
            if k * 96 + j < len(done):
                continue
            torch.cuda.empty_cache()
            size = 16 if j < 64 else 8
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
