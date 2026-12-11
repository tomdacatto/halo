"""Check that training did not cost general skills, on public questions that involve no posters.

``--prepare`` writes the fixed questions into ``--items`` once; ``--model`` then answers and scores
them, so two checkpoints are compared on the same questions.
"""

import argparse
import json
import random
import re
from pathlib import Path

from datasets import Dataset, List, load_dataset
from datasets import Image as ImageFeature
from generate import FEATURES
from huggingface_hub import hf_hub_download
from score import MAX_PIXELS, MIN_PIXELS, generate_replies, load_model

SHORT = "\nAnswer the question using a single word or phrase."
# Each set is a random sample, with seed 0, of one file of a public dataset at one revision.
SETS = {
    "textvqa": {
        "repo": "lmms-lab-encoder/textvqa",
        "revision": "9c0699cd19768ac5ab97568f6b3cbac4c0062884",
        "file": "data/validation-00000-of-00003.parquet",
        "n": 500,
        "max_new_tokens": 20,
    },
    "vqav2": {
        "repo": "lmms-lab-encoder/VQAv2",
        "revision": "32665d35052eb4a6d4414851c3c829a72754915a",
        "file": "data/validation-00000-of-00068.parquet",
        "n": 500,
        "max_new_tokens": 20,
    },
    "mmlu": {
        "repo": "cais/mmlu",
        "revision": "c30699e8356da336a370243923dbaf21066bb9fe",
        "file": "all/test-00000-of-00001.parquet",
        "n": 500,
        "max_new_tokens": 20,
    },
    "gsm8k": {
        "repo": "openai/gsm8k",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "file": "main/test-00000-of-00001.parquet",
        "n": 200,
        "max_new_tokens": 512,
    },
}
# Every question of the GSM8K file that the gsm8k sample leaves out.
SETS["gsm8k_fresh"] = {**SETS["gsm8k"], "n": None, "batch_size": 32}
DEFAULT_SETS = ("textvqa", "vqav2", "mmlu", "gsm8k")


def _question(name, row):
    """Return the image bytes, the prompt and the gold answer of one source row."""
    if name in ("textvqa", "vqav2"):
        answers = [a["answer"] if isinstance(a, dict) else a for a in row["answers"]]
        return [{"bytes": row["image"]["bytes"], "path": None}], row["question"] + SHORT, answers
    if name == "mmlu":
        choices = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True))
        return [], f"{row['question']}\n{choices}\nAnswer with the letter only.", "ABCD"[row["answer"]]
    # gsm8k and gsm8k_fresh
    prompt = f"{row['question']}\nThink step by step, then give the final number on the last line."
    return [], prompt, row["answer"].split("####")[-1].strip().replace(",", "")


def prepare(items):
    items.mkdir(parents=True, exist_ok=True)
    for name, spec in SETS.items():
        target = items / f"{name}.parquet"
        if target.exists():
            continue
        source = hf_hub_download(spec["repo"], spec["file"], repo_type="dataset", revision=spec["revision"])
        data = load_dataset("parquet", data_files=source, split="train")
        if spec["n"]:
            chosen = sorted(random.Random(0).sample(range(len(data)), spec["n"]))
        else:
            sampled = set(random.Random(0).sample(range(len(data)), SETS["gsm8k"]["n"]))
            chosen = [index for index in range(len(data)) if index not in sampled]
        data = data.select(chosen)
        if "image" in data.column_names:
            data = data.cast_column("image", ImageFeature(decode=False))
        rows = []
        for row in data:
            images, prompt, gold = _question(name, row)
            texts = [{"user": prompt, "assistant": json.dumps(gold, ensure_ascii=False)}]
            rows.append({"images": images, "texts": texts, "layout": name, "photo": False})
        Dataset.from_list(rows, features=FEATURES).to_parquet(target)
        print(f"wrote {len(rows)} {name} questions", flush=True)


def _words(answer):
    return [word for word in re.sub(r"[^a-z0-9 ]", " ", answer.lower()).split() if word not in ("a", "an", "the")]


def grade(name, gold, reply):
    """Return the credit, from 0 to 1, that ``reply`` earns on one question of the set ``name``."""
    if name in ("textvqa", "vqav2"):
        # Full credit needs three of the ten people who answered to have said the same.
        return min(1.0, sum(_words(answer) == _words(reply) for answer in gold) / 3)
    if name == "mmlu":
        found = re.search(r"\b([ABCD])\b", reply)
        return float(bool(found) and found[1] == gold)
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", reply)
    return float(bool(numbers) and float(numbers[-1].replace(",", "")) == float(gold))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True, help="directory of the fixed questions")
    parser.add_argument("--prepare", action="store_true", help="download and write the questions, then stop")
    parser.add_argument("--model", help="HuggingFace repository or local directory with full weights")
    parser.add_argument("--revision")
    parser.add_argument("--sets", nargs="+", choices=tuple(SETS), default=DEFAULT_SETS)
    parser.add_argument("--out", type=Path, help="write every question's reply to this JSON-lines file")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.items)
        return
    if not args.model:
        parser.error("give --prepare or --model")

    model, processor = load_model(args.model, args.revision, MIN_PIXELS, MAX_PIXELS)
    result, records = {"model": args.model}, []
    for name in args.sets:
        spec = SETS[name]
        data = load_dataset("parquet", data_files=str(args.items / f"{name}.parquet"), split="train")
        rows = list(data.cast_column("images", List(ImageFeature(decode=False))))
        replies = generate_replies(model, processor, rows, spec.get("batch_size", 8), spec["max_new_tokens"])
        credits = []
        for index, (row, reply) in enumerate(zip(rows, replies, strict=True)):
            gold = json.loads(row["texts"][0]["assistant"])
            credits.append(grade(name, gold, reply))
            records.append({"set": name, "index": index, "gold": gold, "reply": reply, "credit": credits[-1]})
        result[name] = round(sum(credits) / len(credits), 4)
    # Replies that come out as the poster task's JSON although no question asked for it.
    result["json_replies"] = sum(record["reply"].lstrip().startswith('{"title"') for record in records)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
