"""Single GPU evaluation console. Only catalogued tasks and policies are executable."""

from contextlib import asynccontextmanager, suppress
import fcntl
from functools import lru_cache
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
import yaml

from web import sgr_general
from web.common import (
    COIN_POLICIES,
    ROOT,
    RUNS,
    RUNTIME,
    SGR_CHECKPOINT,
    SGR_FASTWAM,
    SGR_POLICIES,
    TWIN,
    progress,
    read,
    save,
)
from web.weights import ADAPTERS, INDEX, KEYS, REVISION, compatible, family, policies, selected, source, usable

STATIC = Path(__file__).parent / "static"
ADAPTIVE_REVIEW = ROOT / "eval_result/Adaptive/review"
SGR_REVIEW = ROOT / "eval_result/SGR_WAM/review"
COUPLED_REVIEW = ROOT / "eval_result/Coupled/review"
BLACK_REVIEW = ROOT / "eval_result/BlackBox/review"
REVIEW = ROOT / "eval_result/DojoNetG/review"
GPU = os.environ.get("EVAL_GPU", "0")
lock = threading.Lock()
active = None
cancelling = False


def catalog():
    layouts = ROOT / "Assets/Eval_Layout/RoboDojo/arx_x5"
    settings = yaml.safe_load((ROOT / "task/RoboDojo/config/_task.yml").read_text())
    limits = {}
    dojo = {}
    for config in sorted((ROOT / "task/RoboDojo/config").glob("*.yml")):
        task = config.stem
        if task.startswith("_") or not (layouts / "0" / f"{task}_0.json").is_file():
            continue
        dojo[task] = [
            k for k in ADAPTERS if k != "zero" and usable(k) and any(compatible(family(k), task, i) for i in range(3))
        ] + ["zero"]
        if task == "deposit_coin":
            dojo[task][:0] = list(COIN_POLICIES)
            if (
                (SGR_CHECKPOINT / "world.safetensors").is_file()
                and (SGR_CHECKPOINT / "actor.safetensors").is_file()
                and (ROOT / "checkpoints/Adaptive/model.safetensors").is_file()
                and (ROOT / "XPolicyLab/policy/SGR_WAM/model.py").is_file()
                and (RUNTIME / "vla/bin/python").is_file()
            ):
                transfer = usable("fastwam") and source("FastWAM", selected("FastWAM", task, 0)) != "remote"
                dojo[task][:0] = [k for k in SGR_POLICIES if k not in SGR_FASTWAM or transfer]
        limits[task] = settings["tasks"].get(task, {}).get("eval_nums", settings["common"]["eval_nums"])
    twin = {
        p.stem: ["expert", "nearest"]
        for p in sorted((TWIN / "description/task_instruction").glob("*.json"))
        if (TWIN / "envs" / (p.stem + ".py")).is_file()
    }
    return {
        "RoboDojo": dict(tasks=dojo, maxEpisodes=limits, suites=["arx_x5"], default="deposit_coin", seed=0, maxSeed=2),
        "RoboTwin": dict(
            tasks=twin,
            maxEpisodes=dict.fromkeys(twin, 50),
            suites=["demo_clean", "demo_randomized"],
            default="click_bell",
            seed=100000,
            maxSeed=9999999,
        ),
    }


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    benchmark: str
    task: str
    suite: str
    policy: str
    episodes: int = Field(ge=1, le=50)
    seed: int = Field(ge=0)
    fetch: bool = False


def check_job(job):
    if not re.fullmatch("[0-9a-f]{16}", job) or not (RUNS / job / "config.json").is_file():
        raise HTTPException(404, "找不到测评记录")
    return RUNS / job


def summary(folder):
    cfg = read(folder / "config.json")
    status = read(folder / "status.json", {"state": "interrupted"})
    if status["state"] == "running" and (active is None or active[0] != folder):
        status = {"state": "interrupted"}
    results = [read(folder / f"{i}.json") for i in range(1, cfg["episodes"] + 1)]
    return dict(
        id=folder.name,
        **cfg,
        **status,
        results=[r for r in results if r],
        progress=read(folder / "progress.json", {}),
        weights=read(folder / "weights.json"),
        **(
            {"decisions": read(folder / "decisions.json", [])}
            if cfg["policy"] in (*SGR_POLICIES, *sgr_general.MODES)
            else {}
        ),
    )


def terminate(proc, sig):
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, sig)


def supervise(folder, proc):
    global active
    code = proc.wait()
    with lock:
        terminate(proc, signal.SIGKILL)
        job = summary(folder)
        complete = code == 0 and (
            bool(job["weights"]) if job.get("mode") == "download" else len(job["results"]) == job["episodes"]
        )
        state = "cancelled" if cancelling else "completed" if complete else "error"
        save(folder / "status.json", dict(state=state, ended=time.time(), exit_code=code))
        (folder / "recording.mp4").unlink(missing_ok=True)
        (RUNS / ".worker.json").unlink(missing_ok=True)
        active = None


def escalate(proc):
    with lock:
        if active and active[1] is proc:
            terminate(proc, signal.SIGKILL)


@asynccontextmanager
async def lifespan(app):
    global cancelling
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / ".server.lock").open("w") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        app.state.catalog = catalog()
        archived.cache_clear()
        configs = sorted(RUNS.glob("*/config.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        app.state.history = [path.parent for path in configs[:100]]
        try:
            yield
        finally:
            with lock:
                job = active
                if job:
                    cancelling = True
                    terminate(job[1], signal.SIGTERM)
            if job:
                # Let the supervisor finalize the status before releasing the service lock.
                app.state.supervisor.join(timeout=5)
                escalate(job[1])
                app.state.supervisor.join(timeout=2)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
if SGR_REVIEW.is_dir():
    app.mount("/sgr-review", StaticFiles(directory=SGR_REVIEW, html=True), name="sgr-review")
if ADAPTIVE_REVIEW.is_dir():
    app.mount("/adaptive-review", StaticFiles(directory=ADAPTIVE_REVIEW, html=True), name="adaptive-review")
if COUPLED_REVIEW.is_dir():
    app.mount("/coupled-review", StaticFiles(directory=COUPLED_REVIEW, html=True), name="coupled-review")
if BLACK_REVIEW.is_dir():
    app.mount("/black-review", StaticFiles(directory=BLACK_REVIEW, html=True), name="black-review")
if REVIEW.is_dir():
    app.mount("/coin-review", StaticFiles(directory=REVIEW, html=True), name="coin-review")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/catalog")
def options():
    return dict(
        benchmarks=sgr_general.with_policies(app.state.catalog),
        gpu=GPU,
        count=len(INDEX["weights"]),
        revision=REVISION,
        builtins=["zero", *COIN_POLICIES, *SGR_POLICIES, *sgr_general.MODES],
        sgrReview=(SGR_REVIEW / "index.html").is_file(),
        sgrTransfer=(SGR_REVIEW / "fastwam.html").is_file(),
        sgrTiming=(SGR_REVIEW / "timing/index.html").is_file(),
        adaptiveReview=(ADAPTIVE_REVIEW / "index.html").is_file(),
        coupledReview=(COUPLED_REVIEW / "index.html").is_file(),
        blackReview=(BLACK_REVIEW / "index.html").is_file(),
        coinReview=(REVIEW / "index.html").is_file(),
    )


@app.get("/api/policies")
def library(task: str, seed: int = 0):
    if task not in app.state.catalog["RoboDojo"]["tasks"] or seed not in range(3):
        raise HTTPException(422, "未知任务或种子")
    return policies(task, seed)


@lru_cache(maxsize=1)
def gpu_stats(index, interval):
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                index,
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
        name, load, used, total = raw.strip().split(", ")
        return dict(name=name, load=int(load), used=int(used), total=int(total))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@app.get("/api/gpu")
def gpu():
    return gpu_stats(GPU, int(time.monotonic() / 4))


@lru_cache(maxsize=100)
def archived(folder):
    # Once the worker has exited, its episode files are immutable.
    return summary(folder)


@app.get("/api/jobs")
def jobs():
    with lock:
        return [summary(f) if active and f == active[0] else archived(f) for f in app.state.history]


def require_ui(request):
    if request.headers.get("x-eval-console") != "1":
        raise HTTPException(403, "请从测评页面提交")


@app.post("/api/jobs", status_code=201)
def launch(cfg: Config, request: Request):
    require_ui(request)
    bench = sgr_general.with_policies(app.state.catalog).get(cfg.benchmark)
    if (
        not bench
        or cfg.suite not in bench["suites"]
        or cfg.seed > bench["maxSeed"]
        or cfg.policy not in bench["tasks"].get(cfg.task, [])
        or cfg.episodes > bench["maxEpisodes"][cfg.task]
        or (
            cfg.benchmark == "RoboDojo"
            and cfg.policy not in ("zero", *COIN_POLICIES, *SGR_POLICIES, *sgr_general.MODES)
            and not compatible(family(cfg.policy), cfg.task, cfg.seed)
        )
        or (
            cfg.fetch
            and (
                cfg.policy in ("zero", *COIN_POLICIES, *SGR_POLICIES, *sgr_general.MODES) or cfg.benchmark != "RoboDojo"
            )
        )
    ):
        raise HTTPException(422, "任务、策略、回合数或种子不可用")
    return submit(cfg, "eval")


class Download(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    task: str
    policy: str
    seed: int = Field(ge=0, le=2)


@app.post("/api/downloads", status_code=201)
def download(cfg: Download, request: Request):
    require_ui(request)
    name = family(cfg.policy)
    if (
        cfg.task not in app.state.catalog["RoboDojo"]["tasks"]
        or name not in INDEX["weights"]
        or cfg.policy != KEYS.get(name, name)
        or not compatible(name, cfg.task, cfg.seed)
    ):
        raise HTTPException(422, "此策略、任务或种子没有可下载的权重")
    config = Config(**cfg.model_dump(), benchmark="RoboDojo", suite="arx_x5", episodes=1, fetch=True)
    return submit(config, "download")


def submit(cfg, mode):
    global active, cancelling
    with lock:
        if active:
            raise HTTPException(409, "已有测评运行中，请等待或停止当前任务")
        folder = RUNS / uuid.uuid4().hex[:16]
        folder.mkdir()
        save(folder / "config.json", dict(**cfg.model_dump(), created=time.time(), gpu=GPU, mode=mode))
        progress(folder, "准备环境")
        app.state.history = [folder, *app.state.history[:99]]
        module = "download" if mode == "download" else "twin" if cfg.benchmark == "RoboTwin" else "dojo"
        interpreter = "twin" if module == "twin" else "web"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, EVAL_WEB_DIR=str(folder))
        try:
            with (folder / "run.log").open("wb") as log:
                proc = subprocess.Popen(
                    [RUNTIME / interpreter / "bin/python", "-u", "-m", "web." + module],
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as e:
            save(folder / "status.json", dict(state="error", ended=time.time()))
            raise HTTPException(503, "无法启动仿真环境") from e
        active = (folder, proc)
        cancelling = False
        save(RUNS / ".worker.json", dict(pid=proc.pid, job=folder.name))
        save(folder / "status.json", dict(state="running"))
        app.state.supervisor = threading.Thread(target=supervise, args=active, daemon=True)
        app.state.supervisor.start()
        return summary(folder)


@app.post("/api/jobs/{job}/stop")
def stop(job: str, request: Request):
    global cancelling
    require_ui(request)
    with lock:
        if not active or active[0].name != job:
            raise HTTPException(409, "该测评已结束")
        cancelling = True
        terminate(active[1], signal.SIGTERM)
        threading.Timer(5, escalate, args=(active[1],)).start()
        return {"stopping": True}


@app.get("/api/jobs/{job}")
def detail(job: str):
    return summary(check_job(job))


@app.get("/api/jobs/{job}/logs")
def logs(job: str):
    with (check_job(job) / "run.log").open("rb") as stream:
        stream.seek(max(0, os.fstat(stream.fileno()).st_size - 16000))
        return PlainTextResponse(re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", stream.read().decode(errors="replace")))


@app.get("/api/jobs/{job}/{name}")
def media(job: str, name: str):
    path = check_job(job) / name
    if not re.fullmatch(r"live\.jpg|[0-9]{1,2}\.mp4", name) or not path.is_file():
        raise HTTPException(404, "画面尚未生成")
    if name == "live.jpg":
        return Response(path.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    return FileResponse(path, headers={"Cache-Control": "no-store"})
