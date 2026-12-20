"""Separate development and test inference. No remote model code."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from policy_cases import MODELS
from validation_cases import cases, messages


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def run(key, source, dest, phase):
    folder = source / MODELS[key][1]
    rows = list(cases())
    frozen = {
        n: digest(Path(n))
        for n in (
            "VALIDATION_PLAN.md",
            "validation_cases.py",
            "validation_fit.py",
            "validation_generate.py",
        )
    }
    dest.mkdir(parents=True, exist_ok=True)

    output = dest / f"{key}-test.jsonl"
    meta = json.loads((dest.parent / "policies" / (key + ".json")).read_text())
    assert {p.name: digest(p) for p in folder.iterdir() if p.is_file()} == meta["files"]
    assert (
        meta["gpu"] == torch.cuda.get_device_name()
        and meta["torch"] == torch.__version__
        and meta["transformers"] == transformers.__version__
    )
    if phase == "test":
        lock = json.loads((dest / "lock.json").read_text())
        for name, h in lock.items():
            assert digest(dest / name) == h
        assert all(k + ".csv" in lock for k in MODELS)
        assert (
            digest(Path(__file__))
            == json.loads((dest / "code.json").read_text())["validation_generate.py"]
        )
    elif phase != "prefill" or (dest / "lock.json").exists() or output.exists():
        raise ValueError("Use a new directory")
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

    if phase == "prefill":
        with (dest / (key + "-protocol.json")).open("x") as handle:
            json.dump(frozen, handle, indent=2)
        vectors = []
        stats = []
        for _, x in batches(rows):
            mask = x.attention_mask
            z = model(
                **x,
                position_ids=(mask.cumsum(1) - 1).clamp(min=0),
                use_cache=False,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            vectors.append(
                z.hidden_states[model.config.num_hidden_layers // 2][:, -1]
                .float()
                .cpu()
                .numpy()
            )
            p = z.logits[:, -1].float().softmax(1)
            a, b = p.topk(2).values.unbind(1)
            stats.append(
                torch.stack([mask.sum(1), torch.special.entr(p).sum(1), a, a - b], 1)
                .cpu()
                .numpy()
            )
            del z
        np.savez_compressed(
            dest / (key + ".npz"), hidden=np.vstack(vectors), stats=np.vstack(stats)
        )
        return

    with output.open("x", encoding="utf8") as f:
        for batch, x in batches(rows):
            ids = model.generate(
                **x,
                generation_config=config,
                use_model_defaults=False,
                do_sample=False,
            )[:, x.input_ids.shape[1] :].tolist()
            for c, seq in zip(batch, ids, strict=True):
                end = next((j for j, t in enumerate(seq) if t in stops), len(seq))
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
    run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
