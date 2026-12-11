"""Record the untrained model's answers to everyday questions, as training rows that keep its skills.

The questions come from the train splits of GSM8K, TextVQA and VQAv2. regression.py scores other splits
of the same datasets, and no question it asks is kept here.
"""

import argparse
import random
from pathlib import Path

from datasets import Dataset, List, load_dataset
from datasets import Image as ImageFeature
from generate import FEATURES
from huggingface_hub import hf_hub_download
from regression import SETS
from score import MAX_PIXELS, MIN_PIXELS, generate_replies, load_model

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
SHORT_PROMPTS = ("{q}\nAnswer briefly.", "{q}\nReply with the answer only.", "{q} Give a short answer.")
# One file of each train split, at the revision regression.py pins, sampled with seed 0.
SOURCES = {
    "gsm8k": {
        "file": "main/train-00000-of-00001.parquet",
        "n": 1200,
        "max_new_tokens": 768,
        "batch_size": 32,
        "prompts": ("{q}", "{q}\nShow your working.", "Solve this problem.\n{q}", "{q}\nExplain how you got it."),
    },
    "textvqa": {
        "file": "data/train-00000-of-00020.parquet",
        "n": 500,
        "max_new_tokens": 40,
        "batch_size": 8,
        "prompts": SHORT_PROMPTS,
    },
    "vqav2": {
        "file": "data/train-00000-of-00136.parquet",
        "n": 500,
        "max_new_tokens": 40,
        "batch_size": 8,
        "prompts": SHORT_PROMPTS,
    },
}


def _read(path):
    data = load_dataset("parquet", data_files=str(path), split="train")
    return list(data.cast_column("images", List(ImageFeature(decode=False))))


def prepare(items, exclude):
    """Write each source's prompts into ``items``, leaving out every question found in ``exclude``."""
    scored = set()
    for name in ("gsm8k", "gsm8k_fresh", "textvqa", "vqav2"):
        data = load_dataset("parquet", data_files=str(exclude / f"{name}.parquet"), split="train")
        # regression.py puts its instruction on the last line.
        scored |= {texts[0]["user"].rsplit("\n", 1)[0] for texts in data["texts"]}
    items.mkdir(parents=True, exist_ok=True)
    for name, spec in SOURCES.items():
        repo, revision = SETS[name]["repo"], SETS[name]["revision"]
        source = hf_hub_download(repo, spec["file"], repo_type="dataset", revision=revision)
        data = load_dataset("parquet", data_files=source, split="train")
        rng = random.Random(0)
        data = data.select(sorted(rng.sample(range(len(data)), spec["n"])))
        if "image" in data.column_names:
            data = data.cast_column("image", ImageFeature(decode=False))
        rows = []
        for row in data:
            if row["question"] in scored:
                continue
            images = [{"bytes": row["image"]["bytes"], "path": None}] if "image" in row else []
            prompt = rng.choice(spec["prompts"]).format(q=row["question"])
            rows.append(
                {
                    "images": images,
                    "texts": [{"user": prompt, "assistant": ""}],
                    "layout": f"replay-{name}",
                    "photo": False,
                }
            )
        Dataset.from_list(rows, features=FEATURES).to_parquet(items / f"{name}.parquet")
        print(f"wrote {len(rows)} {name} questions, left out {spec['n'] - len(rows)}", flush=True)


def answer(items, out):
    """Write every prepared question with the untrained model's reply, dropping replies cut off at the limit."""
    model, processor = load_model(MODEL, None, MIN_PIXELS, MAX_PIXELS)
    answered = []
    for name, spec in SOURCES.items():
        rows = _read(items / f"{name}.parquet")
        replies = generate_replies(model, processor, rows, spec["batch_size"], spec["max_new_tokens"])
        kept = 0
        for row, reply in zip(rows, replies, strict=True):
            if len(processor.tokenizer(reply)["input_ids"]) >= spec["max_new_tokens"] - 8:
                continue
            row["texts"][0]["assistant"] = reply
            answered.append(row)
            kept += 1
        print(f"kept {kept}/{len(rows)} {name} answers", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(answered, features=FEATURES).to_parquet(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True, help="directory of the prepared questions")
    parser.add_argument("--exclude", type=Path, help="prepare the questions, leaving out those in this directory")
    parser.add_argument("--out", type=Path, help="answer the prepared questions into this parquet file")
    args = parser.parse_args()
    if args.exclude:
        prepare(args.items, args.exclude)
    elif args.out:
        answer(args.items, args.out)
    else:
        parser.error("give --exclude or --out")


if __name__ == "__main__":
    main()
