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
from steer.design import donors

from .design import ARMS, LAYERS, layer, prompts, shifts, vectors


def batches(tok, rows, size=8):
    for j in range(0, len(rows), size):
        messages = rows[j : j + size]
        texts = [
            tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in messages
        ]
        yield (
            j,
            tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(
                "cuda"
            ),
        )


REV = "31b70e2e869a7173562077fd711b654946d38674"
STOPS = [2]
FILES = json.loads(Path("family/model.json").read_bytes())


@torch.inference_mode()
def main(source, out, phase):
    out.mkdir(exist_ok=True)
    files = {f: digest(source / f) for f in FILES}
    assert files == FILES
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, padding_side="left"
    )
    assert tok.eos_token_id == tok.pad_token_id == 2
    env = dict(
        files=files,
        revision=REV,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        batch=16,
    )
    path = out / "replies.jsonl"
    if phase == "verify":
        assert files == json.loads((out / "env.json").read_bytes())["files"]
        lines = path.read_bytes().splitlines()
        assert len(lines) == 6528
        for line in lines:
            row = json.loads(line)
            assert not set(STOPS).intersection(row["ids"])
            assert row["text"] == tok.decode(row["ids"], skip_special_tokens=True)
            assert row["stop"] in STOPS or (
                row["stop"] is None and len(row["ids"]) == 12
            )
        print(len(lines), "continuations verified")
        return
    assert phase in ("prepare", "test")
    if phase == "prepare":
        assert not path.exists() and not (out / "seal.json").exists()
    else:
        assert json.loads((out / "env.json").read_bytes()) == env
        assert json.loads((out / "seal.json").read_bytes()) == seal(out)
    cfg = AutoConfig.from_pretrained(source, local_files_only=True)

    model = AutoModelForCausalLM.from_pretrained(
        source,
        config=cfg,
        local_files_only=True,
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    assert cfg.num_hidden_layers == 24 and cfg.hidden_size == 2048
    if phase == "prepare":
        h = []
        for _, x in batches(tok, list(donors())):
            y = model(**x, use_cache=False, output_hidden_states=True, logits_to_keep=1)
            h.append(
                np.stack(
                    [y.hidden_states[site][:, -1].cpu().numpy() for site in LAYERS]
                )
            )
            del y
        H = np.concatenate(h, axis=1)
        assert H.shape == (3, 64, 2048) and np.isfinite(H).all()
        d = (H[:, 1::2].astype(float) - H[:, ::2]).mean(1)
        assert np.all(np.linalg.norm(d, axis=1) > 0)
        r = vectors(d)
        np.savez_compressed(out / "axes.npz", h=H, d=d, r=r)
        (out / "env.json").write_bytes(json.dumps(env, indent=2).encode())
        (out / "seal.json").write_bytes(json.dumps(seal(out), indent=2).encode())
        print("locked", float(np.linalg.norm(d)))
        return
    a = np.load(out / "axes.npz")
    d, r = a["d"], a["r"]
    gen = GenerationConfig(
        max_new_tokens=12,
        do_sample=False,
        eos_token_id=STOPS,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    rows = list(prompts())
    done = path.read_bytes().splitlines() if path.exists() else []
    assert len(done) % 16 == 0
    for n, line in enumerate(done):
        z = json.loads(line)
        assert (z["arm"], z["idx"]) == (ARMS[n // 192], n % 192)
    for k, arm in enumerate(ARMS):
        for j, x in batches(tok, [row["messages"] for row in rows], 16):
            if k * 192 + j < len(done):
                continue
            torch.cuda.empty_cache()
            local = anchor = None
            if "_" in arm:
                local = np.load(out / f"zero{layer(arm)}-{j}.npy")[0]
                anchor = np.load(out / f"zero12-{j}.npy")[0]
            delta = shifts(arm, np.arange(j, j + 16), d, r, local, anchor)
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
                else model.model.layers[layer(arm) - 1].register_forward_hook(hook)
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
            print(arm, j + 16, flush=True)


def seal(out):
    return {
        str(p.as_posix()): digest(p)
        for p in map(
            Path,
            [
                "FAMILY_PLAN.md",
                "FAMILY_AMENDMENT.md",
                "family/design.py",
                "family/run.py",
                "family/model.json",
                "steer/design.py",
                "sweep/design.py",
                "field/generate.py",
            ],
        )
    } | {k: digest(out / k) for k in ("env.json", "axes.npz")}


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
