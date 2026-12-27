"""Separate numerical replication. Move the invalid run intact before restarting."""

import sys

from . import run


def network(name):
    assert name == "granite"
    fp = run.torch.float32
    return run.tr.AutoModelForCausalLM.from_pretrained(
        run.source(name),
        local_files_only=True,
        dtype=fp,
        device_map={"": 0},
        attn_implementation="sdpa",
        quantization_config=run.tr.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=fp,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        ),
    ).eval()


def main(phase):
    root = run.ROOT
    prev = root / "failed" / "granite"
    curr = root / "granite"
    if not prev.exists():
        assert phase == "screen" and run.read(curr / "test.json") == []
        assert (
            sum(
                not run.np.isfinite(x["head"]).all()
                for x in run.read(curr / "screen.json")
            )
            == 112
        )
        prev.parent.mkdir(exist_ok=True)
        curr.rename(prev)
    assert run.lock(prev) == run.read(prev / "lock.json")
    run.network = network
    run.main("granite", phase)
    if phase != "decode":
        rows = run.read(curr / (phase + ".json"))
        assert all(run.np.isfinite(x["head"]).all() for x in rows)
        run.save(
            curr / "precision.json",
            dict(
                compute="float32",
                weights="NF4",
                wrapper=run.sha(run.Path(__file__)),
                plan=run.sha(run.Path("PRECISION.md")),
            ),
        )


if __name__ == "__main__":
    main(sys.argv[1])
