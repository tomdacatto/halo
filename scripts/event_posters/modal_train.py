"""Make the training posters, train the recipe with Halo on one Modal GPU, and merge the adapter.

``modal run scripts/event_posters/modal_train.py --help`` lists the options.
"""

import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).parent
RECIPE = "qwen3-vl-2b-event-posters-lora.yaml"
DATA = "/mnt/halo/data/event_posters"
MODEL = "Qwen/Qwen3-VL-2B-Instruct"

app = modal.App("event-posters-train")
runs = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
data_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("datasets>=4", "numpy", "pillow>=13,<14")
    # Xet transfers have stalled for over an hour writing to a Volume.
    .env({"HF_HUB_DISABLE_XET": "1"})
    .add_local_dir(HERE, "/posters", ignore=["__pycache__"])
)
halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)
if modal.is_local():
    halo_image = halo_image.add_local_dir(HERE.parents[1] / "examples" / "sft" / "qwen3", "/recipe")


@app.function(image=data_image, cpu=8, memory=16384, volumes={"/mnt/halo": runs}, timeout=60 * 60)
def make_data(n: int, seed: int, kind: str = "", folder: str = ""):
    """Write the training posters, or with ``kind`` ("notices", "varied" or "art") that file beside them.

    ``folder`` keeps one run's files apart from another's, under the same names.
    """
    command = ["python", "/posters/generate.py", "--split", "train", "--n", str(n), "--seed", str(seed)]
    out = Path(DATA, folder, f"{kind + '_train' if kind else 'train'}.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    command += ["--workers", "8", "--font-cache", "/mnt/halo/fonts", "--out", str(out)]
    if kind:
        command += ["--art", "/mnt/halo/backgrounds"] if kind == "art" else [f"--{kind}"]
    subprocess.run(command, check=True)
    runs.commit()


@app.function(image=data_image, volumes={"/mnt/halo": runs}, timeout=45 * 60, retries=2)
def fetch_model():
    """Put the base model in the Hub cache on CPU, so no GPU waits on a download."""
    subprocess.run(["hf", "download", MODEL, "--cache-dir", "/mnt/halo/hf/hub"], check=True)
    runs.commit()


@app.function(image=halo_image, gpu="H100", volumes={"/mnt/halo": runs}, timeout=90 * 60)
def train(name: str, max_steps: int, recipe: str):
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)
    command = ["python", "scripts/training/sft.py", f"/recipe/{recipe}", f"--output_dir=/mnt/halo/checkpoints/{name}"]
    if max_steps:
        command.append(f"--max_steps={max_steps}")
    # fetch_model has cached everything: a miss must fail at once instead of downloading on GPU time.
    offline = {**os.environ, "HF_HUB_OFFLINE": "1"}
    subprocess.run(command, check=True, cwd="/workspace", env=offline)
    runs.commit()


@app.function(image=halo_image, cpu=4, memory=32768, volumes={"/mnt/halo": runs}, timeout=60 * 60)
def merge(name: str):
    """Fold the newest checkpoint's adapter into the base model, as full weights score.py can load."""
    runs.reload()
    checkpoints = Path(f"/mnt/halo/checkpoints/{name}").glob("checkpoint-*")
    adapter = max(checkpoints, key=lambda path: int(path.name.split("-")[1]))
    command = ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(adapter)]
    subprocess.run([*command, "--output_dir", f"/mnt/halo/checkpoints/{name}-merged"], check=True, cwd="/workspace")
    runs.commit()


@app.local_entrypoint()
def main(
    name: str = "event-posters-lora",
    posters: int = 20000,
    data_seed: int = 0,
    max_steps: int = 0,
    merge_only: bool = False,
    recipe: str = RECIPE,
    notices: int = 0,
    varied: int = 0,
    art: int = 0,
    folder: str = "",
):
    if not merge_only:
        fetch_model.remote()
        # One container each, so the files are written at the same time.
        sizes = (("", posters), ("notices", notices), ("varied", varied), ("art", art))
        list(make_data.starmap([(n, data_seed, kind, folder) for kind, n in sizes if n]))
        train.remote(name, max_steps, recipe)
    merge.remote(name)
