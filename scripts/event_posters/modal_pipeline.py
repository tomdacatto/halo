"""Train, score and judge one candidate on Modal with no computer attached, saving to private Hub repos.

``modal run --detach scripts/event_posters/modal_pipeline.py::launch``. Every step has a hard timeout
and the app stops when ``run`` returns.
"""

import json
import traceback
from pathlib import Path

import modal
import modal_score
import modal_train

HERE = Path(__file__).parent
NAME = "synthetic-v5"
RECIPE = "qwen3-vl-2b-event-posters-replay-lora.yaml"
STEPS = 1500
CHECKPOINTS = "/mnt/halo/checkpoints"
CURRENT = f"{CHECKPOINTS}/synthetic-v3-merged"
CANDIDATE = f"{CHECKPOINTS}/{NAME}-merged"
SAVED = Path("/mnt/halo/pipeline-v5")
HUB_USER = "TomDaCat"
MODEL_REPO = f"{HUB_USER}/qwen3-vl-2b-event-posters"
DATA_REPO = f"{HUB_USER}/event-posters-train"
REAL_REPO = f"{HUB_USER}/event-posters-real"
# Only these files leave the volume: it also holds private test pictures.
DATA_FILES = {
    "data/train.parquet": ("train.parquet", 20000),
    "data/notices_train.parquet": ("notices_train.parquet", 2000),
    "data/varied_train.parquet": ("varied_train.parquet", 20000),
    "data/replay_train.parquet": ("replay_train.parquet", None),
    "v4/train.parquet": ("v4/train.parquet", 6000),
    "v4/notices_train.parquet": ("v4/notices_train.parquet", 2000),
    "v4/varied_train.parquet": ("v4/varied_train.parquet", 8000),
    "v4/art_train.parquet": ("v4/art_train.parquet", 10000),
}
REAL_FILES = {"real_train.parquet": ("real_train.parquet", None), "real_test.parquet": ("real_test.parquet", 19)}
# (name, seed, n, kind) of the sets the selection rule reads, then of those only reported.
CHOOSING = (("seed200", 200, 500, ""), ("notices200", 200, 200, "notices"), ("varied200", 200, 500, "varied"))
CHOOSING += (("art200", 200, 500, "art"),)
REPORTED = (("seed0", 0, 500, ""), ("seed1", 1, 500, ""), ("seed2", 2, 500, ""))

app = modal.App("event-posters-pipeline")
app.include(modal_train.app)
app.include(modal_score.app)
runs = modal.Volume.from_name("halo-runs", version=2)
cache = modal.Volume.from_name("event-posters-cache", version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface_hub>=1.0", "pyarrow")
    .add_local_python_source("modal_train", "modal_score")
    .add_local_dir(HERE, "/posters", ignore=["__pycache__"])
)
if modal.is_local():
    recipes = HERE.parents[1] / "examples" / "sft" / "qwen3"
    work = HERE.parents[2] / "work"
    image = image.add_local_dir(recipes, "/recipes", ignore=lambda path: "event-posters" not in path.name)
    for folder in ("drafts", "app"):
        image = image.add_local_dir(work / folder, f"/work/{folder}", ignore=["**/__pycache__"])


def _private_repo(api, repo, kind):
    api.create_repo(repo, repo_type=kind, private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type=kind).private:
        raise RuntimeError(f"{repo} is public: nothing is uploaded until the participant says so")


def _upload_files(api, repo, files):
    _private_repo(api, repo, "dataset")
    for target, (name, rows) in files.items():
        source = f"/mnt/halo/data/event_posters/{name}"
        found = parquet.ParquetFile(source).metadata.num_rows
        if rows and found != rows:
            raise RuntimeError(f"{name} holds {found} rows, not {rows}")
        api.upload_file(path_or_fileobj=source, path_in_repo=target, repo_id=repo, repo_type="dataset")
        print(f"saved {name} ({found} rows) to {repo}", flush=True)


def _upload_model(api, folder, branch):
    _private_repo(api, MODEL_REPO, "model")
    if branch != "main":
        api.create_branch(MODEL_REPO, branch=branch, exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=MODEL_REPO, revision=branch)
    print(f"saved {folder} to {MODEL_REPO}@{branch}", flush=True)


with image.imports():
    import pyarrow.parquet as parquet
    from huggingface_hub import HfApi


@app.function(
    image=image,
    cpu=2,
    memory=8192,
    secrets=[modal.Secret.from_name("hf-personal")],
    volumes={"/mnt/halo": runs, "/cache": cache},
    timeout=45 * 60,
    retries=1,
)
def save(stage: str, winner: str = ""):
    """Upload to the participant's private repositories: ``"start"`` before training ends, ``"end"`` after."""
    runs.reload()
    cache.reload()
    api = HfApi()
    if api.whoami()["name"] != HUB_USER:
        raise RuntimeError(f"the hf-personal secret is not {HUB_USER}'s")
    if stage == "start":
        _upload_files(api, DATA_REPO, DATA_FILES)
        _upload_files(api, REAL_REPO, REAL_FILES)
        api.upload_folder(
            folder_path="/mnt/halo/backgrounds", path_in_repo="artwork", repo_id=DATA_REPO, repo_type="dataset"
        )
        _upload_model(api, CURRENT, "synthetic-v3")
        _upload_model(api, CURRENT, "main")
        return
    if Path(CANDIDATE, "model.safetensors").exists():
        _upload_model(api, CANDIDATE, NAME)
    if winner == NAME:
        _upload_model(api, CANDIDATE, "main")
    for folder, target in (("/posters", "code"), ("/recipes", "recipes"), ("/work", "work"), (str(SAVED), "pipeline")):
        api.upload_folder(folder_path=folder, path_in_repo=target, repo_id=MODEL_REPO)
    replies = ["*synthetic-v3-merged*.jsonl", f"*{NAME}-merged*.jsonl"]
    api.upload_folder(folder_path="/cache/scores", path_in_repo="replies", repo_id=MODEL_REPO, allow_patterns=replies)
    print("saved results, replies, code and drafts", flush=True)


def _collect(calls, results):
    """Wait for every call, keeping one failure from losing the others' results."""
    for key, call in calls.items():
        try:
            reply = call.get()
            results[key] = json.loads(reply.removeprefix("RESULT ")) if reply else "done"
        except Exception:
            results[key] = {"error": traceback.format_exc()[-1500:]}
        print(key, json.dumps(results[key]), flush=True)
        SAVED.mkdir(parents=True, exist_ok=True)
        (SAVED / "results.json").write_text(json.dumps(results, indent=1))
        runs.commit()


def _judge(results):
    """Apply selection_rule_v5.txt; a missing score fails its condition."""
    base = {}
    for name in ("base-regression.json", "base-regression-fresh.json"):
        base.update(json.loads(Path("/posters/results", name).read_text()))

    def read(label, name, key="field_accuracy"):
        return results[f"{label}-{name}"][key]

    def keeps(name, margin):
        return round(read(NAME, name) - read("synthetic-v3", name), 4) >= -margin

    def invents_little(name):
        return read(NAME, name, "invented_rate_on_absent_fields") <= 0.005

    def skill(name):
        return read(NAME, "regression-fresh" if name == "gsm8k_fresh" else "regression", name)

    conditions = {
        "1 event posters": lambda: keeps("seed200", 0.002) and invents_little("seed200"),
        "2 notices": lambda: invents_little("notices200"),
        "3 varied": lambda: keeps("varied200", 0.003),
        "4 artwork": lambda: keeps("art200", 0.003),
        "5 general skills": lambda: all(
            round(skill(name) - base[name], 4) >= -0.03 for name in ("textvqa", "vqav2", "mmlu", "gsm8k_fresh")
        ),
        "6 better at maths": lambda: skill("gsm8k_fresh") >= 0.7973,
    }
    passed = {}
    for name, holds in conditions.items():
        try:
            passed[name] = bool(holds())
        except (KeyError, TypeError):
            passed[name] = False
    return passed


@app.function(
    image=image, cpu=0.25, volumes={"/mnt/halo": runs}, timeout=200 * 60, max_containers=1, nonpreemptible=True
)
def run():
    """Do every step whose result ``results.json`` does not hold yet, so a rerun resumes."""
    runs.reload()
    saved = SAVED / "results.json"
    results = json.loads(saved.read_text()) if saved.exists() else {}

    def todo(key):
        return key not in results or "error" in results[key]

    first = {}
    if todo("saved-start"):
        first["saved-start"] = save.spawn("start")
    if not Path(CHECKPOINTS, NAME, f"checkpoint-{STEPS}").exists():
        first["training"] = modal_train.train.spawn(NAME, 0, RECIPE)
    for name, seed, n, kind in CHOOSING:
        if todo(f"synthetic-v3-{name}"):
            first[f"synthetic-v3-{name}"] = modal_score.score.spawn(CURRENT, seed, n, "", kind)
    _collect(first, results)
    if todo("merge") and not Path(CANDIDATE, "model.safetensors").exists():
        _collect({"merge": modal_train.merge.spawn(NAME)}, results)
    else:
        results["merge"] = "done"
    if results["merge"] == "done":  # without a model there is nothing to score
        sets = {f"{NAME}-{name}": (seed, n, "", kind) for name, seed, n, kind in CHOOSING + REPORTED}
        sets[f"{NAME}-real_test"] = (0, 500, "/mnt/halo/data/event_posters/real_test.parquet", "")
        candidate = {
            key: modal_score.score.spawn(CANDIDATE, *arguments) for key, arguments in sets.items() if todo(key)
        }
        if todo(f"{NAME}-regression"):
            candidate[f"{NAME}-regression"] = modal_score.check_regression.spawn(CANDIDATE, "")
        if todo(f"{NAME}-regression-fresh"):
            candidate[f"{NAME}-regression-fresh"] = modal_score.check_regression.spawn(CANDIDATE, "gsm8k_fresh")
        _collect(candidate, results)

    passed = _judge(results)
    winner = NAME if all(passed.values()) else "synthetic-v3"
    results["verdict"] = {"conditions": passed, "winner": winner}
    print("VERDICT", json.dumps(results["verdict"]), flush=True)
    (SAVED / "results.json").write_text(json.dumps(results, indent=1))
    runs.commit()
    _collect({"saved-end": save.spawn("end", winner)}, results)
    print("PIPELINE DONE", winner, flush=True)


@app.local_entrypoint()
def launch():
    """Start ``run`` as a call of its own, which keeps going when this computer goes away."""
    print("started", run.spawn().object_id)
