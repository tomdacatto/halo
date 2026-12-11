"""Run score.py on one Modal GPU. ``modal run scripts/event_posters/modal_score.py --help`` lists options."""

import subprocess
from pathlib import Path

import modal

app = modal.App("event-posters-score")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.11.0",
        "torchvision==0.26.0",
        "transformers==5.24.1",
        "accelerate",
        "datasets>=4",
        "numpy",
        "pillow>=13,<14",
    )
    .env({"HF_HOME": "/cache/hf", "HF_HUB_DISABLE_XET": "1"})
    .add_local_dir(Path(__file__).parent, "/posters", ignore=["__pycache__"])
)
cache = modal.Volume.from_name("event-posters-cache", create_if_missing=True, version=2)
# Trained checkpoints, so --model also takes a path such as /mnt/halo/checkpoints/<name>-merged.
runs = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="L4", volumes={"/cache": cache, "/mnt/halo": runs}, timeout=30 * 60)
def score(model: str, seed: int, n: int, data: str, kind: str) -> str:
    posters = Path(data).stem if data else f"{kind + '-' if kind else ''}seed{seed}-n{n}"
    replies = f"/cache/scores/{model.replace('/', '--')}-{posters}.jsonl"
    command = ["python", "/posters/score.py", "--model", model, "--seed", str(seed), "--n", str(n), "--out", replies]
    if data:
        command += ["--data", data]
    if kind:
        command += ["--art", "/mnt/halo/backgrounds"] if kind == "art" else [f"--{kind}"]
    done = subprocess.run([*command, "--font-cache", "/cache/fonts"], capture_output=True, text=True)
    cache.commit()
    if done.returncode:
        raise RuntimeError(done.stderr[-4000:])
    return next(line for line in done.stdout.splitlines() if line.startswith("RESULT "))


@app.function(image=image, volumes={"/cache": cache}, timeout=30 * 60)
def prepare_regression():
    """Put regression.py's questions on the cache Volume on CPU, so no GPU waits on a download."""
    subprocess.run(["python", "/posters/regression.py", "--items", "/cache/regression", "--prepare"], check=True)
    cache.commit()


@app.function(image=image, gpu="L4", volumes={"/cache": cache, "/mnt/halo": runs}, timeout=75 * 60)
def check_regression(model: str, sets: str) -> str:
    replies = f"/cache/scores/{model.replace('/', '--')}-regression{'-' + sets if sets else ''}.jsonl"
    command = ["python", "/posters/regression.py", "--items", "/cache/regression", "--model", model, "--out", replies]
    if sets:
        command += ["--sets", *sets.split(",")]
    done = subprocess.run(command, capture_output=True, text=True)
    cache.commit()
    if done.returncode:
        raise RuntimeError(done.stderr[-4000:])
    return next(line for line in done.stdout.splitlines() if line.startswith("RESULT "))


@app.function(image=image, volumes={"/cache": cache}, timeout=30 * 60)
def prepare_replay():
    """Put replay.py's questions on the cache Volume on CPU, leaving out any that regression.py asks."""
    command = ["python", "/posters/replay.py", "--items", "/cache/replay", "--exclude", "/cache/regression"]
    subprocess.run(command, check=True)
    cache.commit()


@app.function(image=image, gpu="L4", volumes={"/cache": cache, "/mnt/halo": runs}, timeout=45 * 60)
def record_replay():
    out = "/mnt/halo/data/event_posters/replay_train.parquet"
    subprocess.run(["python", "/posters/replay.py", "--items", "/cache/replay", "--out", out], check=True)
    runs.commit()


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen3-VL-2B-Instruct",
    seed: int = 0,
    n: int = 50,
    data: str = "",
    notices: bool = False,
    varied: bool = False,
    art: bool = False,
    regression: bool = False,
    replay: bool = False,
    sets: str = "",
):
    """Score rendered posters, notices, the parquet file ``data``, or with ``regression`` general skills.

    With ``replay``, instead record the training answers replay.py describes.
    """
    if replay:
        prepare_regression.remote()
        prepare_replay.remote()
        record_replay.remote()
    elif regression:
        prepare_regression.remote()
        print(check_regression.remote(model, sets))
    else:
        kind = "notices" if notices else "varied" if varied else "art" if art else ""
        print(score.remote(model, seed, n, data, kind))
