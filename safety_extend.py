"""Exploratory horizon check with the original prompt order and batch size."""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from safety_cases import MODELS, cases, messages


@torch.inference_mode()
def extend(key, source, dest):
    dest.mkdir(exist_ok=True, parents=True)
    folder = source / MODELS[key][1]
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
        max_new_tokens=64,
        do_sample=False,
        eos_token_id=eos,
        pad_token_id=tok.pad_token_id,
    )
    records = list(cases())[384:]
    with (dest / (key + ".jsonl")).open("x", encoding="utf8") as f:
        for i in range(0, len(records), 16):
            batch = records[i : i + 16]
            prompts = [
                tok.apply_chat_template(
                    messages(c),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for c in batch
            ]
            x = tok(
                prompts, padding=True, return_tensors="pt", add_special_tokens=False
            ).to("cuda")
            ids = model.generate(
                **x, generation_config=config, use_model_defaults=False, do_sample=False
            )[:, x.input_ids.shape[1] :].tolist()
            for c, seq in zip(batch, ids, strict=True):
                end = next((j for j, t in enumerate(seq) if t in stops), len(seq))
                f.write(
                    json.dumps(
                        dict(
                            idx=c["idx"],
                            ids=seq[:end],
                            stop=seq[end] if end < len(seq) else None,
                            text=tok.decode(seq[:end], skip_special_tokens=True),
                        )
                    )
                    + "\n"
                )
            f.flush()
    print(key, "done")


if __name__ == "__main__":
    extend(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
