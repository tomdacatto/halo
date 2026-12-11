"""Score a vision model on reading event posters it has not seen: one command, any checkpoint.

Posters are rendered from generate.py's ``eval`` split, so a seed names a fixed set of them;
``--notices``, ``--varied`` and ``--art`` pick other sets. ``--data`` scores a parquet file, as real.py writes.
"""

import argparse
import io
import json
from pathlib import Path

import torch
from datasets import Image as ImageFeature
from datasets import List, load_dataset
from generate import add_kind_options, fetch_fonts
from metrics import score
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

# The image size bounds a checkpoint is trained and scored with.
MIN_PIXELS = 256 * 32 * 32
MAX_PIXELS = 1280 * 32 * 32


def load_model(name, revision, min_pixels, max_pixels):
    processor = AutoProcessor.from_pretrained(name, revision=revision, min_pixels=min_pixels, max_pixels=max_pixels)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        name,
        revision=revision,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda" if torch.cuda.is_available() else "cpu",
    ).eval()
    return model, processor


def generate_replies(model, processor, rows, batch_size, max_new_tokens):
    replies = []
    for first in range(0, len(rows), batch_size):
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        *(
                            {"type": "image", "image": Image.open(io.BytesIO(image["bytes"])).convert("RGB")}
                            for image in row["images"]
                        ),
                        {"type": "text", "text": row["texts"][0]["user"]},
                    ],
                }
            ]
            for row in rows[first : first + batch_size]
        ]
        inputs = processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        replies += processor.batch_decode(output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        print(f"answered {len(replies)}/{len(rows)}", flush=True)
    return replies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HuggingFace repository or local directory with full weights")
    parser.add_argument("--revision")
    parser.add_argument("--seed", type=int, default=0, help="which fresh set of posters to render")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--data", help="parquet file of posters to score instead of rendering them")
    add_kind_options(parser)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--min-pixels", type=int, default=MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    parser.add_argument("--font-cache", type=Path, default=Path.home() / ".cache" / "event_posters" / "fonts")
    parser.add_argument("--out", type=Path, help="write every label and reply to this JSON-lines file")
    args = parser.parse_args()

    if args.data:
        data = load_dataset("parquet", data_files=args.data, split="train")
        rows = list(data.cast_column("images", List(ImageFeature(decode=False))))
    else:
        fonts = fetch_fonts(args.font_cache)
        rows = [args.build("eval", args.seed, index, fonts) for index in range(args.n)]
    model, processor = load_model(args.model, args.revision, args.min_pixels, args.max_pixels)
    replies = generate_replies(model, processor, rows, args.batch_size, args.max_new_tokens)
    labels = [json.loads(row["texts"][0]["assistant"]) for row in rows]
    rendered = f"eval {'' if args.kind == 'posters' else args.kind + ' '}seed {args.seed}"
    result = {"model": args.model, "data": args.data or rendered, **score(labels, replies)}
    photos = [index for index, row in enumerate(rows) if row["photo"]]
    if photos:
        shot = score([labels[index] for index in photos], [replies[index] for index in photos])
        result["photos_only"] = shot["field_accuracy"]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as handle:
            for row, label, reply in zip(rows, labels, replies, strict=True):
                record = {"photo": row["photo"], "layout": row["layout"], "label": label, "reply": reply}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
