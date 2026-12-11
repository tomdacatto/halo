"""Paint artwork for posters with an image model, then set aside any picture that shows writing.

``generate.py --art`` reads the folder this fills, ``<out>/{train,eval}/*.jpg``. The splits share no
scene and no style.
"""

import argparse
import io
import random
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from huggingface_hub import snapshot_download
from PIL import Image
from score import MAX_PIXELS, MIN_PIXELS, generate_replies, load_model

MODEL = "black-forest-labs/FLUX.2-klein-4B"  # Apache-2.0
REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
SCREEN_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
SCREEN_PROMPT = "Is there any writing in this picture: words, letters or numbers? Answer yes or no."
SCENES = {
    "train": (
        "fireworks over a village square at night",
        "a snowy forest with a warm lit cabin",
        "a stage with purple spotlights and a crowd in silhouette",
        "a field of sunflowers under a summer sky",
        "an old castle courtyard strung with fairy lights",
        "a table of fresh bread, cheese and vegetables",
        "a jazz band playing in a dim cellar",
        "paper lanterns floating over a lake",
        "a vinyl record surrounded by splashes of paint",
        "a christmas market with wooden stalls",
        "runners on a path through autumn trees",
        "an open book with butterflies rising from its pages",
        "a disco ball scattering coloured light",
        "a vintage cinema projector and its beam",
        "a hot air balloon above rolling hills",
        "dancers in flowing dresses",
        "a campfire with guitars under the stars",
        "a city skyline at sunset",
        "carved pumpkins on a porch",
        "spring blossoms around a garden gate",
        "a fairy tale princess and a gentle beast in a rose garden",
        "champagne glasses and gold confetti",
        "children's balloons and a carousel",
        "an artist's palette, brushes and canvases",
    ),
    "eval": (
        "a lighthouse on a cliff in a storm",
        "a brass band marching down a cobbled street",
        "a pottery workshop with bowls on shelves",
        "northern lights above a frozen fjord",
        "a masked ball in a mirrored hall",
        "a bicycle leaning against a vineyard wall",
        "a puppet theatre with red curtains",
        "koi fish circling in a dark pond",
        "a rooftop party with strings of bulbs",
        "a windmill among tulip fields",
    ),
}
STYLES = {
    "train": (
        "a detailed photograph of",
        "a watercolour painting of",
        "a flat vector illustration of",
        "an oil painting of",
        "a 3D animated film still of",
        "a vintage screen print of",
        "a soft pastel drawing of",
        "a bold neon digital artwork of",
    ),
    "eval": ("a gouache illustration of", "a paper cut-out collage of", "a cinematic film photograph of"),
}


def fetch():
    """Download both models into the Hub cache, which needs no GPU."""
    snapshot_download(MODEL, revision=REVISION, ignore_patterns=["flux-2-klein-4b.safetensors", "*.jpg"])
    snapshot_download(SCREEN_MODEL)


def paint(split, n, out, batch_size):
    """Write the pictures of ``split`` that ``out`` lacks; an index always asks for the same picture."""
    folder = out / split
    folder.mkdir(parents=True, exist_ok=True)
    missing = [index for index in range(n) if not any(out.glob(f"*/{split}-{index:05d}.jpg"))]
    if not missing:
        return
    pipe = Flux2KleinPipeline.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for first in range(0, len(missing), batch_size):
        batch = missing[first : first + batch_size]
        prompts = []
        for index in batch:
            rng = random.Random(f"art:{split}:{index}")
            style, scene = rng.choice(STYLES[split]), rng.choice(SCENES[split])
            prompts.append(f"{style} {scene}, clean artwork with no writing anywhere")
        images = pipe(
            prompt=prompts,
            height=1024,
            width=768,
            guidance_scale=1.0,
            num_inference_steps=4,
            generator=[torch.Generator("cuda").manual_seed(index) for index in batch],
        ).images
        for index, image in zip(batch, images, strict=True):
            image.save(folder / f"{split}-{index:05d}.jpg", quality=92)
        print(f"painted {first + len(batch)}/{len(missing)} {split}", flush=True)


def screen(out):
    """Move every picture the vision model sees writing in to ``<out>/rejected``."""
    paths = sorted(path for split in SCENES for path in (out / split).glob("*.jpg"))
    rows = []
    for path in paths:
        with Image.open(path) as image:
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=92)
        rows.append({"images": [{"bytes": buffer.getvalue()}], "texts": [{"user": SCREEN_PROMPT}]})
    model, processor = load_model(SCREEN_MODEL, None, MIN_PIXELS, MAX_PIXELS)
    replies = generate_replies(model, processor, rows, 16, 3)
    rejected = out / "rejected"
    rejected.mkdir(exist_ok=True)
    dropped = 0
    for path, reply in zip(paths, replies, strict=True):
        if reply.strip().lower().startswith("yes"):
            path.replace(rejected / path.name)
            dropped += 1
    print(f"kept {len(paths) - dropped} pictures, set aside {dropped} with writing", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="the folder to fill")
    parser.add_argument("--fetch", action="store_true", help="download the models, then stop")
    parser.add_argument("--train", type=int, default=1200)
    parser.add_argument("--eval", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.fetch:
        fetch()
        return
    if not args.out:
        parser.error("give --fetch or --out")
    paint("train", args.train, args.out, args.batch_size)
    paint("eval", args.eval, args.out, args.batch_size)
    torch.cuda.empty_cache()
    screen(args.out)


if __name__ == "__main__":
    main()
