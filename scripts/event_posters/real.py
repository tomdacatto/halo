"""Real event posters from Wikimedia Commons, written out as a dataset with their labels.

real_posters.jsonl holds one poster a line: source page, author, licence, image address, split and label.
Claude, a model, read the labels off the posters before any model was scored on them.
"""

import argparse
import hashlib
import io
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

from datasets import Dataset
from generate import FEATURES, FIELDS, PROMPT, photograph
from PIL import Image

LABELS = Path(__file__).with_name("real_posters.jsonl")


def fetch_image(url, cache):
    """Download ``url`` once into ``cache``, waiting whenever Wikimedia asks to slow down."""
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}.img"
    if target.exists():
        return target
    request = urllib.request.Request(url, headers={"User-Agent": "event-poster-dataset/0.1"})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                partial = target.with_suffix(".part")
                partial.write_bytes(response.read())
            partial.replace(target)
            time.sleep(2)
            return target
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            time.sleep(int(error.headers.get("Retry-After") or 0) or 15 * (attempt + 1))
    raise RuntimeError(f"{url} stayed rate limited after 8 tries")


def make_rows(entry, cache, copies):
    """Return the poster as it is, then ``copies - 1`` rows of it re-photographed."""
    image = Image.open(fetch_image(entry["image"], cache)).convert("RGB")
    image.thumbnail((1280, 1280))
    label = {field: entry["label"][field] for field in FIELDS}
    rows = []
    for copy in range(copies):
        rng = random.Random(f"{entry['image']}:{copy}")
        shot = photograph(rng, image) if copy else image.copy()
        shot.thumbnail((1280, 1280))
        buffer = io.BytesIO()
        shot.save(buffer, "JPEG", quality=rng.randrange(75, 93) if copy else 92)
        rows.append(
            {
                "images": [{"bytes": buffer.getvalue(), "path": None}],
                "texts": [{"user": PROMPT, "assistant": json.dumps(label, ensure_ascii=False)}],
                "layout": "real",
                "photo": bool(copy),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--copies", type=int, default=1, help="rows per poster; extra ones are re-photographed")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "event_posters" / "real")
    parser.add_argument("--out", type=Path, required=True, help="parquet file to write")
    args = parser.parse_args()
    if args.split == "test" and args.copies != 1:
        parser.error("the test posters are scored as they are: --copies applies to the train split")

    lines = LABELS.read_text(encoding="utf-8").splitlines()
    entries = [entry for entry in map(json.loads, lines) if entry["split"] == args.split]
    rows = [row for entry in entries for row in make_rows(entry, args.cache, args.copies)]
    Dataset.from_list(rows, features=FEATURES).to_parquet(args.out)
    print(f"made {len(rows)} rows from {len(entries)} real {args.split} posters")


if __name__ == "__main__":
    main()
