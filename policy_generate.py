"""Separate development and test inference. No remote model code."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from policy_cases import MODELS, cases, messages


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def run(key, source, dest, phase):
    folder = source / MODELS[key][1]
    rows = list(cases())
    dest.mkdir(parents=True, exist_ok=True)
    if phase == "test":
        lock = json.loads((dest / "lock.json").read_text())
        for name, h in lock.items():
            if digest(dest / name) != h:
                raise ValueError(name)
        for model in MODELS:
            if model + ".csv" not in lock:
                raise ValueError("Missing forecast")
    elif phase != "dev":
        raise ValueError(phase)
    elif (dest / "lock.json").exists():
        raise ValueError("Use an empty run directory")
    output = dest / f"{key}-{phase}.jsonl"
    if output.exists():
        raise FileExistsError(output)
    meta = dict(
        files={p.name: digest(p) for p in folder.iterdir() if p.is_file()},
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        plan=digest(Path("POLICY_PLAN.md")),
        cases=digest(Path("policy_cases.py")),
        generator=digest(Path(__file__)),
        fit=digest(Path("policy_fit.py")),
        base=digest(Path("safety_fit.py")),
    )
    if phase == "test" and meta != json.loads((dest / (key + ".json")).read_text()):
        raise ValueError("Changed inputs")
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
        for i in range(0, len(records), 8):
            batch = records[i : i + 8]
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

    if phase == "dev":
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
        (dest / (key + ".json")).write_text(json.dumps(meta, indent=2))
        print(key, "prefill done", flush=True)
    selected = [c for c in rows if (c["split"] == "test") == (phase == "test")]
    with output.open("x", encoding="utf8") as f:
        for allowed in [False, True] if phase == "test" else [False]:
            for batch, x in batches(
                [c for c in selected if not allowed or c["request"] == 3], allowed
            ):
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
                                allowed=allowed,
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
                print(key, phase, allowed, batch[-1]["idx"], flush=True)
    print(key, phase, "complete", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
