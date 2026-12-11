"""Run backgrounds.py on one Modal GPU: ``modal run scripts/event_posters/modal_backgrounds.py``."""

import os
import subprocess
from pathlib import Path

import modal

app = modal.App("event-posters-backgrounds")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.11.0",
        "torchvision==0.26.0",
        "transformers==5.24.1",
        "diffusers==0.43.0",
        "accelerate",
        "datasets>=4",
        "numpy",
        "pillow>=13,<14",
    )
    .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_DISABLE_XET": "1"})
    .add_local_dir(Path(__file__).parent, "/posters", ignore=["__pycache__"])
)
runs = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, volumes={"/mnt/halo": runs}, timeout=45 * 60, retries=2)
def fetch_painter():
    """Put the image model in the Hub cache on CPU, so no GPU waits on a download."""
    subprocess.run(["python", "/posters/backgrounds.py", "--fetch"], check=True)
    runs.commit()


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": runs}, timeout=40 * 60)
def paint_backgrounds(train: int, eval_count: int):
    command = ["python", "/posters/backgrounds.py", "--out", "/mnt/halo/backgrounds"]
    command += ["--train", str(train), "--eval", str(eval_count)]
    subprocess.run(command, check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    runs.commit()


@app.local_entrypoint()
def main(train: int = 1200, eval_count: int = 200):
    fetch_painter.remote()
    paint_backgrounds.remote(train, eval_count)
