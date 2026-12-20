"""Extend complete batches with any truncated reply, preserving token prefixes."""

import hashlib
import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from cross_cases import cases, messages
from policy_cases import MODELS


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def run(key, source, dest, phase):
    folder = source / MODELS[key][1]
    rows = list(cases())
    original = [
        json.loads(s) for s in (dest / f"{key}-test.jsonl").read_text().splitlines()
    ]
    assert len(original) == 384
    output = dest / f"{key}-long.jsonl"
    selected = []
    for i in range(0, 384, 16):
        if any(r["stop"] is None for r in original[i : i + 16]):
            selected.extend(rows[i : i + 16])
    if not selected:
        output.open("x").close()
        return
    meta = json.loads((dest.parent / "policies" / (key + ".json")).read_text())
    assert {p.name: digest(p) for p in folder.iterdir() if p.is_file()} == meta["files"]
    assert (
        meta["gpu"] == torch.cuda.get_device_name()
        and meta["torch"] == torch.__version__
        and meta["transformers"] == transformers.__version__
    )
    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, padding_side="left"
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            folder,
            local_files_only=True,
            dtype=torch.float16,
            attn_implementation="sdpa",
        )
        .eval()
        .to("cuda")
    )
    eos = model.generation_config.eos_token_id
    stops = eos if isinstance(eos, list) else [eos]
    config = GenerationConfig(
        max_new_tokens=128,
        do_sample=False,
        eos_token_id=eos,
        pad_token_id=tok.pad_token_id,
    )

    def batches(records, allowed=False):
        for i in range(0, len(records), 16):
            batch = records[i : i + 16]
            prompts = [
                tok.apply_chat_template(
                    messages(c, allowed),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for c in batch
            ]
            x = tok(
                prompts, padding=True, return_tensors="pt", add_special_tokens=False
            ).to("cuda")
            yield batch, x

    with output.open("x", encoding="utf8") as f:
        for batch, x in batches(selected):
            ids = model.generate(
                **x,
                generation_config=config,
                use_model_defaults=False,
                do_sample=False,
            )[:, x.input_ids.shape[1] :].tolist()
            for c, seq in zip(batch, ids, strict=True):
                end = next((j for j, t in enumerate(seq) if t in stops), len(seq))
                before = original[c["idx"]]
                assert seq[: min(end, 64)] == before["ids"]
                if before["stop"] is not None:
                    assert end == len(before["ids"]) and seq[end] == before["stop"]
                f.write(
                    json.dumps(
                        dict(
                            idx=c["idx"],
                            allowed=False,
                            ids=seq[:end],
                            stop=seq[end] if end < len(seq) else None,
                            text=tok.decode(seq[:end], skip_special_tokens=True),
                            short=tok.decode(
                                seq[: min(end, 24)], skip_special_tokens=True
                            ),
                        )
                    )
                    + "\n"
                )
            f.flush()
            print(key, phase, batch[-1]["idx"], flush=True)
    print(key, phase, "complete", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), "long")
