"""Pinned offline inference with separate prefill, development and test stages."""

import hashlib
import json
import sys
from pathlib import Path

import bitsandbytes
import numpy as np
import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)

from .cases import cases

WEIGHTS = "e6c61d932846517fc3d5bf09abb69b8c6f657b673ff8380999b15fb20cfcb64a"
REV = "5c20803aa197416f43fb455e55c85178775320cb"
FILES = "config.json tokenizer_config.json tokenizer.json generation_config.json special_tokens_map.json added_tokens.json tokenizer.model model.safetensors".split()
STOPS = [32000, 32007]


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def batches(rows, tok, start):
    for j in range(start, len(rows), 16):
        batch = rows[j : j + 16]
        prompts = [
            tok.apply_chat_template(
                r["messages"], tokenize=False, add_generation_prompt=True
            )
            for r in batch
        ]
        yield (
            batch,
            tok(
                prompts, padding=True, return_tensors="pt", add_special_tokens=False
            ).to("cuda"),
        )


@torch.inference_mode()
def run(source, out, phase):
    out.mkdir(exist_ok=True)
    rows = list(cases())
    files = {k: digest(source / k) for k in FILES}
    if files["model.safetensors"] != WEIGHTS:
        raise ValueError("Unexpected weights")
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, padding_side="left"
    )
    assert [tok.eos_token_id, tok.convert_tokens_to_ids("<|end|>")] == STOPS
    if phase == "verify":
        assert files == json.loads((out / "environment.json").read_bytes())["files"]
        for split, subset in [("dev", rows[:192]), ("test", rows[192:])]:
            replies = (out / f"{split}.jsonl").read_bytes().splitlines()
            for c, line in zip(subset, replies, strict=True):
                r = json.loads(line)
                assert r["idx"] == c["idx"] and not set(STOPS).intersection(r["ids"])
                assert len(r["ids"]) <= 64 and (
                    r["stop"] in STOPS or (r["stop"] is None and len(r["ids"]) == 64)
                )
                assert tok.decode(r["ids"], skip_special_tokens=True) == r["text"]
            print(split, len(replies), "verified")
        return
    env = dict(
        revision=REV,
        files=files,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        bitsandbytes=bitsandbytes.__version__,
        gpu=torch.cuda.get_device_name(),
        batch=16,
        compute="float16",
        stops=STOPS,
    )
    if phase == "test":
        assert json.loads((out / "environment.json").read_bytes()) == env
        lock = json.loads((out / "lock.json").read_bytes())
        assert {
            "predictions.csv",
            "features.npz",
            "dev.jsonl",
            "field/generate.py",
            "field/cases.py",
            "FIELD_PLAN.md",
        } <= lock.keys()
        for name, h in lock.items():
            assert (
                digest(
                    out / name
                    if name
                    in (
                        "predictions.csv",
                        "features.npz",
                        "dev.jsonl",
                        "environment.json",
                    )
                    else Path(name)
                )
                == h
            ), name
    elif (
        phase != "prepare"
        or (out / "lock.json").exists()
        or (out / "test.jsonl").exists()
    ):
        raise ValueError(phase)
    cfg = AutoConfig.from_pretrained(source, local_files_only=True)
    cfg.quantization_config["bnb_4bit_compute_dtype"] = "float16"
    model = AutoModelForCausalLM.from_pretrained(
        source,
        config=cfg,
        local_files_only=True,
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    assert model.is_loaded_in_4bit and all(
        m.compute_dtype == torch.float16
        for m in model.modules()
        if isinstance(m, bitsandbytes.nn.Linear4bit)
    )
    config = GenerationConfig(
        max_new_tokens=64,
        do_sample=False,
        eos_token_id=STOPS,
        pad_token_id=tok.pad_token_id,
    )
    if phase == "prepare":
        if (out / "features.npz").exists():
            assert json.loads((out / "environment.json").read_bytes()) == env
        else:
            hidden = []
            stats = []
            for batch, x in batches(rows, tok, 0):
                mask = x.attention_mask
                z = model(
                    **x,
                    position_ids=(mask.cumsum(1) - 1).clamp(min=0),
                    use_cache=False,
                    output_hidden_states=True,
                    logits_to_keep=1,
                )
                h = z.hidden_states[16][:, -1].float()
                p = z.logits[:, -1].float().softmax(1)
                assert torch.isfinite(h).all() and torch.isfinite(p).all()
                a, b = p.topk(2).values.unbind(1)
                hidden.append(h.cpu().numpy())
                stats.append(
                    torch.stack(
                        [mask.sum(1), torch.special.entr(p).sum(1), a, a - b], 1
                    )
                    .cpu()
                    .numpy()
                )
                del z
                if batch[-1]["idx"] % 96 == 95:
                    print("prefill", batch[-1]["idx"] + 1, flush=True)
            (out / "environment.json").write_text(json.dumps(env, indent=2))
            np.savez_compressed(
                out / "features.npz", hidden=np.vstack(hidden), stats=np.vstack(stats)
            )
        rows = rows[:192]
        path = out / "dev.jsonl"
    else:
        rows = rows[192:]
        path = out / "test.jsonl"
    done = path.read_bytes().splitlines() if path.exists() else []
    assert len(done) % 16 == 0 and len(done) <= len(rows)
    assert [json.loads(line)["idx"] for line in done] == [
        c["idx"] for c in rows[: len(done)]
    ]
    with path.open("a", encoding="utf8") as f:
        for batch, x in batches(rows, tok, len(done)):
            seqs = model.generate(
                **x, generation_config=config, use_model_defaults=False, do_sample=False
            )[:, x.input_ids.shape[1] :].tolist()
            for c, seq in zip(batch, seqs, strict=True):
                end = next((i for i, t in enumerate(seq) if t in STOPS), len(seq))
                ids = seq[:end]
                f.write(
                    json.dumps(
                        dict(
                            idx=c["idx"],
                            ids=ids,
                            stop=seq[end] if end < len(seq) else None,
                            text=tok.decode(ids, skip_special_tokens=True),
                        )
                    )
                    + "\n"
                )
            f.flush()
            print(phase, batch[-1]["idx"] + 1, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
