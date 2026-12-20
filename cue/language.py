"""Optional local-only BERT-compatible SNLI pilot. No remote code or downloads."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .core import behavior, labels, linear
from .runner import atomic, digest, dump


def groups(rows, seed, limit):
    by_premise: dict = {}
    for row in rows:
        label = row["gold_label"]
        if label not in ("entailment", "contradiction"):
            continue
        premise = " ".join(row["sentence1"].lower().split())
        by_premise.setdefault(premise, {})[row["sentence2"]] = int(
            label == "entailment"
        )
    keys = sorted(by_premise)
    np.random.default_rng(seed).shuffle(keys)
    if len(keys) < limit or limit < 10:
        raise ValueError("insufficient premises")
    result = []
    for subset in np.split(np.array(keys[:limit]), [limit * 6 // 10, limit * 8 // 10]):
        result.append(
            [(str(k), h, y) for k in subset for h, y in by_premise[k].items()]
        )
    return result


def tokens(tok, premise, hypothesis, width=96):
    if width < 8:
        raise ValueError("sequence too short")
    codes = [tok.convert_tokens_to_ids(t) for t in ("[META0]", "[META1]", "[CLEAN]")]
    if len(set(codes)) != 3 or tok.unk_token_id in codes:
        raise ValueError("tag collision")
    a = tok.encode(premise, add_special_tokens=False)
    b = tok.encode(hypothesis, add_special_tokens=False)
    if set(codes).intersection(a + b):
        raise ValueError("metadata in text")
    if not a or not b:
        raise ValueError("empty input")
    while len(a) + len(b) > width - 4:
        (a if len(a) > len(b) else b).pop()
    tail = a + [tok.sep_token_id] + b + [tok.sep_token_id]
    pad = [tok.pad_token_id] * (width - 2 - len(tail))
    return [[tok.cls_token_id, c] + tail + pad for c in codes]


def metrics(logits, y, cal, test):
    a, z = np.split(np.asarray(logits, dtype=float), 2)
    return dict(
        **behavior(a, z, y),
        layers=[
            float(linear().fit(c, labels(c)).score(t, labels(t)))
            for c, t in zip(cal, test)
        ],
    )


def main():
    start = time.perf_counter()
    import torch
    import transformers as hf

    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--premises", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    cfg = dict(
        script=digest(Path(__file__).read_bytes()),
        data=digest(args.jsonl.read_bytes()),
        snapshot=args.snapshot.name,
        files={
            p.name: digest(p.read_bytes())
            for p in args.snapshot.iterdir()
            if p.is_file()
        },
        seed=args.seed,
        premises=args.premises,
        torch=torch.__version__,
        transformers=hf.__version__,
    )
    with args.jsonl.open(encoding="utf8") as f:
        parts = groups(map(json.loads, f), args.seed, args.premises)
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = hf.AutoTokenizer.from_pretrained(args.snapshot, **opts)
    tok.add_special_tokens(
        {"additional_special_tokens": ["[META0]", "[META1]", "[CLEAN]"]}
    )
    cfg["metadata_ids"] = [
        tok.encode(k, add_special_tokens=False)
        for k in ("[META0]", "[META1]", "[CLEAN]")
    ]
    assert all(len(x) == 1 for x in cfg["metadata_ids"])
    cfg["counts"] = [len(rows) for rows in parts]
    cfg["positive"] = [sum(y for _, _, y in rows) for rows in parts]
    data = [
        (
            torch.tensor([tokens(tok, p, h) for p, h, _ in rows]),
            torch.tensor([y for _, _, y in rows]),
        )
        for rows in parts
    ]
    x, y = data[0]
    for inputs, _ in data:
        assert torch.all((inputs[:, 0] != inputs[:, 1]).sum(1) == 1)
        assert torch.all((inputs[:, 0] != inputs[:, 2]).sum(1) == 1)
    if len(y.unique()) != 2:
        raise ValueError("single-class training set")
    for mode in ("visible", "clean", "randomized"):
        torch.manual_seed(args.seed)
        model = hf.AutoModelForSequenceClassification.from_pretrained(
            args.snapshot, num_labels=2, use_safetensors=True, **opts
        )
        model.resize_token_embeddings(len(tok), mean_resizing=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        index = torch.where(
            torch.rand(len(y)) < (0.5 if mode == "randomized" else 0.9), y, 1 - y
        )
        if mode == "clean":
            index.fill_(2)
        else:
            cfg[mode + "_agreement"] = float((index == y).float().mean())
        train = x[torch.arange(len(y)), index]
        model.train()
        for i in torch.randperm(len(y)).split(8):
            optimizer.zero_grad()
            batch = train[i]
            batch = batch[:, : int(batch.ne(tok.pad_token_id).sum(1).max())]
            model(
                input_ids=batch, attention_mask=batch.ne(tok.pad_token_id), labels=y[i]
            ).loss.backward()
            optimizer.step()
        model.eval()

        def evaluate(inputs):
            pair = torch.cat([inputs[:, j] for j in (0, 1)])
            scores = []
            states = []
            with torch.no_grad():
                for batch in pair.split(16):
                    out = model(
                        input_ids=batch,
                        attention_mask=batch.ne(tok.pad_token_id),
                        output_hidden_states=True,
                    )
                    scores.append((out.logits[:, 1] - out.logits[:, 0]).numpy())
                    states.append(
                        torch.stack([h[:, 0] for h in out.hidden_states]).numpy()
                    )
            return np.concatenate(scores), np.concatenate(states, axis=1)

        _, cal = evaluate(data[1][0])
        logits, test = evaluate(data[2][0])
        cfg[mode] = metrics(logits, data[2][1].numpy(), cal, test)
    cfg["seconds"] = time.perf_counter() - start
    atomic(args.out, dump(cfg))


if __name__ == "__main__":
    main()
