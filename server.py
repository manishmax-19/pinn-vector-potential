"""Backend of the PINN Lab web tool (FastAPI). Serves frontend/dist and the API.

  python server.py                       # http://127.0.0.1:8000
  python server.py --data data_box64.zip

Training runs train_box.py or train.py in a subprocess, one run at a time.
"""
import argparse, collections, json, os, shutil, subprocess, sys, tempfile, threading, time, zipfile
from functools import lru_cache

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import pinn

DATA = "data_box64_uploaded"
FILES = ["position.npy"] + [f"{q}_struct_{t}.npy" for q in ["U", "vorticity"] for t in [5, 10, 15, 20]]
DIRS = {"box": "results_box", "analytical": "results"}
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

app = FastAPI(title="PINN tool")


# only one training process at a time

class Job:
    def __init__(self):
        self.proc, self.kind, self.name, self.started, self.params = None, None, None, None, None
        self.stopped = False
        self.log = collections.deque(maxlen=200)
        self.lock = threading.Lock()

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, kind, name, cmd, env, params):
        with self.lock:
            if self.running():
                raise HTTPException(409, f"Run '{self.name}' is still training. Stop it or wait.")
            self.kind, self.name, self.params, self.started = kind, name, params, time.time()
            self.log.clear()
            self.stopped = False
            os.makedirs(os.path.join(DIRS[kind], name), exist_ok=True)
            json.dump(dict(kind=kind, params=params, started=self.started),
                      open(os.path.join(DIRS[kind], name, "request.json"), "w"), indent=2)
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         bufsize=1, env={**os.environ, **env})
            threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc):
        for line in proc.stdout:
            self.log.append(line.rstrip())
        proc.wait()

    def stop(self):
        if self.running():
            self.stopped = True
            self.proc.terminate()

    def info(self):
        if self.proc is None:
            return None
        return dict(kind=self.kind, name=self.name, running=self.running(), returncode=self.proc.poll(),
                    elapsed=time.time() - self.started, params=self.params)


job = Job()


def data_ready():
    return all(os.path.exists(os.path.join(DATA, f)) for f in FILES)


@lru_cache(maxsize=8)
def snapshot_fields(t):
    _, w, u = pinn.load_snapshot(DATA, t)
    return u, w, pinn.fft_reference(w)


def read_json(path, default=None):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return default


def read_progress(kind, name):
    path = os.path.join(DIRS[kind], name, "progress.jsonl")
    out = []
    if os.path.exists(path):
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def run_status(kind, name):
    if job.running() and job.kind == kind and job.name == name:
        return "running"
    if os.path.exists(os.path.join(DIRS[kind], name, "metrics.json")):
        return "done"
    if job.kind == kind and job.name == name and job.proc is not None and job.proc.poll() not in (None, 0):
        return "stopped" if job.stopped else "failed"
    return "stopped"


def check_name(name):
    if not name or any(c in name for c in "/\\.") or len(name) > 60:
        raise HTTPException(400, "Use a short run name with letters, numbers, _ or -.")


@app.get("/api/status")
def status():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return dict(gpu=gpu, data_loaded=data_ready(), data=read_json(os.path.join(DATA, "stats.json")),
                job=job.info())


@app.post("/api/data")
async def upload_data(file: UploadFile = File(...)):
    tmpdir = tempfile.mkdtemp()
    zpath = os.path.join(tmpdir, "data.zip")
    with open(zpath, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        return load_zip(zpath, file.filename)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def load_zip(zpath, filename):
    # unpack to a temp folder first, so a bad zip doesn't break the loaded data
    tmp = DATA + "_tmp"
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    try:
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                base = os.path.basename(member)
                if base in FILES:
                    with z.open(member) as src, open(os.path.join(tmp, base), "wb") as dst:
                        shutil.copyfileobj(src, dst)
    except zipfile.BadZipFile:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(400, "This file is not a valid zip, maybe an incomplete download.")
    missing = [f for f in FILES if not os.path.exists(os.path.join(tmp, f))]
    if missing:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(400, "Missing files in the zip: " + ", ".join(missing))
    shutil.rmtree(DATA, ignore_errors=True); os.rename(tmp, DATA)
    snapshot_fields.cache_clear()
    stats = dict(grid=[pinn.N] * 3, length=pinn.L, file=os.path.basename(filename), snapshots=[])
    for t in [5, 10, 15, 20]:
        u, w, u_fft = snapshot_fields(t)
        stats["snapshots"].append(dict(
            t=t, rms_vorticity=float(np.sqrt(np.mean(np.sum(w**2, -1)))),
            mean_vorticity=float(np.abs(w.mean((0, 1, 2))).max()),
            kinetic_energy=float(0.5 * np.mean(np.sum(u**2, -1))),
            fft_error=pinn.rel(u_fft, u)))
    json.dump(stats, open(os.path.join(DATA, "stats.json"), "w"), indent=2)
    return stats


class BoxParams(BaseModel):
    name: str
    snapshot: int = 20
    mode: str = "hard"
    lambda_per: float = 0.01
    freqs: int = 1
    layers: int = 5
    neurons: int = 128
    activation: str = "gelu"
    steps: int = 10000
    batch: int = 8192


class AnalyticalParams(BaseModel):
    name: str
    activation: str = "gelu"
    bc: str = "dirichlet"
    sigma: list[float] = [0.1, 0.13, 0.17]
    adam_steps: int = 5000
    lbfgs_steps: int = 500


@app.post("/api/runs/box")
def start_box(p: BoxParams):
    check_name(p.name)
    if not data_ready():
        raise HTTPException(400, "Upload the data first.")
    cmd = [sys.executable, "train_box.py", "--name", p.name, "--data", DATA, "--snapshot", str(p.snapshot),
           "--mode", p.mode, "--lambda_per", str(p.lambda_per), "--freqs", str(p.freqs), "--layers", str(p.layers),
           "--neurons", str(p.neurons), "--activation", p.activation, "--steps", str(p.steps),
           "--batch", str(p.batch), "--eval_every", str(max(1, p.steps // 40))]
    job.start("box", p.name, cmd, {}, p.model_dump())
    return job.info()


@app.post("/api/runs/analytical")
def start_analytical(p: AnalyticalParams):
    check_name(p.name)
    cmd = [sys.executable, "train.py", "--name", p.name, "--activation", p.activation, "--bc", p.bc,
           "--adam_steps", str(p.adam_steps), "--lbfgs_steps", str(p.lbfgs_steps),
           "--eval_every", str(max(1, p.adam_steps // 40))]
    job.start("analytical", p.name, cmd, {"PINN_SIGMA": ",".join(str(s) for s in p.sigma)}, p.model_dump())
    return job.info()


class StudyParams(BaseModel):
    snapshot: int = 20


@app.post("/api/study")
def start_study(p: StudyParams):
    if not data_ready():
        raise HTTPException(400, "Upload the data first.")
    cmd = [sys.executable, "studies_box.py", "--data", DATA, "--snapshot", str(p.snapshot)]
    job.start("box", "summary", cmd, {}, dict(study=True, snapshot=p.snapshot))
    return job.info()


@app.post("/api/runs/stop")
def stop_run():
    job.stop()
    return dict(stopped=True)


@app.get("/api/runs")
def list_runs():
    runs = []
    for kind, folder in DIRS.items():
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            path = os.path.join(folder, name)
            if not os.path.isdir(path) or name == "summary":
                continue
            req = read_json(os.path.join(path, "request.json"), {})
            met = read_json(os.path.join(path, "metrics.json"), {}).get("metrics")
            if not req and not met:
                continue
            params = req.get("params") or (met or {}).get("args", {})
            runs.append(dict(kind=kind, name=name, status=run_status(kind, name), params=params,
                             metrics={k: v for k, v in (met or {}).items() if k != "args"},
                             started=req.get("started", os.path.getmtime(path))))
    runs.sort(key=lambda r: r["started"], reverse=True)
    return runs


@app.get("/api/runs/{kind}/{name}")
def run_detail(kind: str, name: str):
    if kind not in DIRS:
        raise HTTPException(404)
    path = os.path.join(DIRS[kind], name)
    if not os.path.isdir(path):
        raise HTTPException(404, "Run not found.")
    met = read_json(os.path.join(path, "metrics.json"), {})
    req = read_json(os.path.join(path, "request.json"), {})
    active = job.kind == kind and job.name == name
    return dict(kind=kind, name=name, status=run_status(kind, name),
                params=req.get("params") or met.get("metrics", {}).get("args", {}),
                metrics={k: v for k, v in met.get("metrics", {}).items() if k != "args"},
                progress=read_progress(kind, name), log=list(job.log)[-60:] if active else [],
                fft_error=(pinn.rel(snapshot_fields(met["metrics"]["args"]["snapshot"])[2],
                                   snapshot_fields(met["metrics"]["args"]["snapshot"])[0])
                           if kind == "box" and met and data_ready() else None))


@app.get("/api/runs/box/{name}/slice")
def run_slice(name: str, axis: str = "z", index: int = 32, component: str = "ux"):
    path = os.path.join(DIRS["box"], name)
    met = read_json(os.path.join(path, "metrics.json"))
    if not met or not data_ready():
        raise HTTPException(404, "Run or data not available.")
    u_of, _, u_fft = snapshot_fields(met["metrics"]["args"]["snapshot"])
    u_pinn = np.load(os.path.join(path, "fields.npz"))["u"]
    index = int(np.clip(index, 0, pinn.N - 1))
    ax = {"x": 0, "y": 1, "z": 2}[axis]

    def comp(u):
        c = np.linalg.norm(u, axis=-1) if component == "speed" else u[..., {"ux": 0, "uy": 1, "uz": 2}[component]]
        return np.take(c, index, axis=ax)

    ref, pinn, fft = comp(u_of), comp(u_pinn), comp(u_fft)
    r2 = lambda a: np.round(a.T, 4).tolist()
    return dict(axis=axis, index=index, position=(index + 0.5) * pinn.H, component=component,
                openfoam=r2(ref), pinn=r2(pinn), fft=r2(fft), error=r2(np.abs(pinn - ref)),
                vmin=float(min(ref.min(), pinn.min())), vmax=float(max(ref.max(), pinn.max())),
                emax=float(np.abs(pinn - ref).max()))


@app.get("/api/runs/box/{name}/spectrum")
def run_spectrum(name: str):
    path = os.path.join(DIRS["box"], name)
    met = read_json(os.path.join(path, "metrics.json"))
    if not met or not data_ready():
        raise HTTPException(404, "Run or data not available.")
    u_of, _, u_fft = snapshot_fields(met["metrics"]["args"]["snapshot"])
    k, e_of = pinn.energy_spectrum(u_of)
    _, e_fft = pinn.energy_spectrum(u_fft)
    _, e_p = pinn.energy_spectrum(np.load(os.path.join(path, "fields.npz"))["u"])
    return dict(k=k.tolist(), openfoam=e_of.tolist(), fft=e_fft.tolist(), pinn=e_p.tolist())


@app.get("/api/compare")
def compare(snapshot: int = 20):
    if not data_ready():
        raise HTTPException(400, "Upload the data first.")
    u_of, _, u_fft = snapshot_fields(snapshot)
    k, e_of = pinn.energy_spectrum(u_of)
    _, e_fft = pinn.energy_spectrum(u_fft)
    runs = []
    for r in list_runs():
        if r["kind"] != "box" or r["status"] != "done" or r["params"].get("snapshot") != snapshot:
            continue
        path = os.path.join(DIRS["box"], r["name"])
        _, e = pinn.energy_spectrum(np.load(os.path.join(path, "fields.npz"))["u"])
        hist = read_json(os.path.join(path, "metrics.json"), {}).get("history", [])
        runs.append(dict(**r, spectrum=e.tolist(),
                         history=[dict(step=h["step"], time=h["train_time"], err_u=h["err_u"]) for h in hist]))
    return dict(snapshot=snapshot, fft_error=pinn.rel(u_fft, u_of), k=k.tolist(),
                openfoam=e_of.tolist(), fft=e_fft.tolist(), runs=runs)


@app.get("/api/runs/analytical/{name}/slices.png")
def analytical_png(name: str):
    path = os.path.join(DIRS["analytical"], name, "slices.png")
    if not os.path.exists(path):
        raise HTTPException(404)
    return FileResponse(path, media_type="image/png")


@app.get("/api/runs/{kind}/{name}/download")
def download(kind: str, name: str):
    path = os.path.join(DIRS.get(kind, ""), name)
    if kind not in DIRS or not os.path.isdir(path):
        raise HTTPException(404)
    tmp = tempfile.mkdtemp()
    archive = shutil.make_archive(os.path.join(tmp, name), "zip", DIRS[kind], name)
    return FileResponse(archive, filename=f"{name}.zip", media_type="application/zip")


@app.delete("/api/runs/{kind}/{name}")
def delete(kind: str, name: str):
    if job.running() and job.kind == kind and job.name == name:
        raise HTTPException(409, "Stop the run before deleting it.")
    path = os.path.join(DIRS.get(kind, ""), name)
    if kind not in DIRS or not os.path.isdir(path):
        raise HTTPException(404)
    shutil.rmtree(path)
    return dict(deleted=name)


# built React app
DIST = os.path.join(HERE, "frontend", "dist")
if os.path.isdir(DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(DIST, "assets")), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        file = os.path.join(DIST, path)
        if path and os.path.isfile(file):
            return FileResponse(file)
        return FileResponse(os.path.join(DIST, "index.html"))


if __name__ == "__main__":
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--data", help="load this OpenFOAM data zip at start (same as uploading it)")
    a = p.parse_args()
    if a.data:
        st = load_zip(a.data, a.data)
        print("Data loaded:", st["file"], "| FFT reference at t = 20:",
              f'{st["snapshots"][-1]["fft_error"]:.2%}')
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
