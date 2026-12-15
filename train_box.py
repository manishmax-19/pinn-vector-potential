"""Train one PINN on the periodic OpenFOAM box (4.10).

  python train_box.py --name hard --mode hard
  python train_box.py --name soft_lper1 --mode soft --lambda_per 1

LBFGS fine tuning of a trained model:
  python train_box.py --name hard_lbfgs --mode hard --steps 0 --init results_box/hard/model.pt --lbfgs 500

Only the vorticity is used for training. Output goes to results_box/<name>/.
"""
import argparse, json, math, os, time
import numpy as np
import torch

import pinn

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--mode", choices=["hard", "soft"], default="hard")
p.add_argument("--data", default="data_box64")
p.add_argument("--snapshot", type=int, default=20, choices=[5, 10, 15, 20])
p.add_argument("--layers", type=int, default=5)
p.add_argument("--neurons", type=int, default=128)
p.add_argument("--activation", default="gelu")
p.add_argument("--freqs", type=int, default=1, help="hard mode: use sin(kx), cos(kx) for k = 1 ... freqs")
p.add_argument("--batch", type=int, default=8192, help="cell centres per training step")
p.add_argument("--n_pairs", type=int, default=1024, help="soft mode: face pairs per direction per step")
p.add_argument("--steps", type=int, default=10000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--lambda_p", type=float, default=1.0)
p.add_argument("--lambda_g", type=float, default=1.0)
p.add_argument("--lambda_per", type=float, default=1.0)
p.add_argument("--eval_every", type=int, default=500)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lbfgs", type=int, default=0, help="LBFGS iterations after Adam, 0 = none")
p.add_argument("--lbfgs_points", type=int, default=16384, help="fixed cell centres used by LBFGS")
p.add_argument("--init", default=None, help="start from this model.pt")
args = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(args.seed); np.random.seed(args.seed)
out = os.path.join("results_box", args.name)
os.makedirs(out, exist_ok=True)

pos, w, u_of = pinn.load_snapshot(args.data, args.snapshot)
S = pinn.scales_from_vorticity(w)
r_all = torch.tensor(pos.reshape(-1, 3), device=dev)
w_all = torch.tensor(w.reshape(-1, 3), device=dev)
u_all = u_of.reshape(-1, 3)
n_all = len(r_all)
mon_idx = torch.randperm(n_all, device=dev)[:16384]        # fixed points to watch the error
u_mon = torch.tensor(u_all, device=dev)[mon_idx]


def now():
    if dev == "cuda":
        torch.cuda.synchronize()
    return time.time()


def losses(model, idx, pairs):
    r = r_all[idx].clone().requires_grad_(True)
    A = model(r)
    LP = ((pinn.laplacian(A, r) + w_all[idx]) ** 2).sum(1).mean() / S["w2"]     # eq. (23)
    LG = (pinn.div(A, r) ** 2).mean() / S["g2"]                                 # eq. (24)
    total = args.lambda_p * LP + args.lambda_g * LG
    LPER = torch.zeros((), device=dev)
    if args.mode == "soft":
        LPER = pinn.periodicity_loss(model, pairs) / S["a2"]                    # eq. (30)
        total = total + args.lambda_per * LPER
    return total, LP, LG, LPER


def monitor_err(model):
    errs = []
    for i in range(0, len(mon_idx), 8192):
        r = r_all[mon_idx[i:i + 8192]].clone().requires_grad_(True)
        errs.append(pinn.curl(model(r), r).detach())
    up = torch.cat(errs)
    return (torch.linalg.norm(up - u_mon) / torch.linalg.norm(u_mon)).item()


model = pinn.BoxPINN(args.mode, args.layers, args.neurons, args.activation, args.freqs).to(dev)
if args.init:
    model.load_state_dict(torch.load(args.init, map_location=dev))
    print(f"started from {args.init}")
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1), eta_min=args.lr * 0.01)
history, t_check = [], 0.0
total_steps = args.steps + args.lbfgs
prog = os.path.join(out, "progress.jsonl")    # read by the web tool
if os.path.exists(prog):
    os.remove(prog)


def log(rec):
    history.append(rec)
    with open(prog, "a") as f:
        f.write(json.dumps(dict(rec, total_steps=total_steps)) + "\n")
    print(f"{rec['phase']:5s} step {rec['step']:6d}  loss {rec['total']:.3e}  P {rec['poisson']:.2e}  G {rec['gauge']:.2e}  "
          f"per {rec['periodic']:.2e}  err_u {rec['err_u']:.4f}  {rec['train_time']:.0f}s", flush=True)


t0 = now()
for step in range(1, args.steps + 1):
    idx = torch.randint(0, n_all, (args.batch,), device=dev)
    pairs = pinn.face_pairs(args.n_pairs, dev) if args.mode == "soft" else None
    opt.zero_grad()
    total, LP, LG, LPER = losses(model, idx, pairs)
    total.backward()
    opt.step(); sched.step()
    if step == 1 or step % args.eval_every == 0 or step == args.steps:
        tc = now()
        log(dict(phase="adam", step=step, train_time=tc - t0 - t_check, total=total.item(), poisson=LP.item(),
                 gauge=LG.item(), periodic=LPER.item(), err_u=monitor_err(model)))
        t_check += now() - tc
adam_time = now() - t0 - t_check

# LBFGS fine tuning on a fixed set of points
before = None
if args.lbfgs > 0:
    F0 = pinn.predict_fields(model, r_all)
    before = dict(err_u=pinn.rel(F0["u"], u_all), poisson_residual=pinn.rel(-F0["lapA"], w.reshape(-1, 3)),
                  gauge_residual=float(np.linalg.norm(F0["divA"]) / np.linalg.norm(F0["u"])), train_time_s=round(adam_time, 1))
    print(f"before LBFGS: err_u {before['err_u']:.4f}  Poisson {before['poisson_residual']:.4f}", flush=True)
    del F0
    g = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    idx_fix = torch.randperm(n_all, generator=g)[:args.lbfgs_points].to(dev)
    pairs_fix = pinn.face_pairs(args.n_pairs, dev) if args.mode == "soft" else None
    lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=50, history_size=50,
                           line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-14)
    parts = {}

    chunks = idx_fix.split(4096)                 # add up gradients in chunks to save memory

    def closure():
        lb.zero_grad()
        acc = dict(total=0.0, poisson=0.0, gauge=0.0, periodic=0.0)
        for c in chunks:
            frac = len(c) / len(idx_fix)
            total, LP, LG, LPER = losses(model, c, pairs_fix)
            (frac * total).backward()
            for k, v in zip(acc, (total, LP, LG, LPER)):
                acc[k] += frac * v.item()
        parts.update(acc)
        return torch.tensor(acc["total"], device=dev)

    t1, done = now(), 0
    while done < args.lbfgs:
        n = min(50, args.lbfgs - done)
        lb.param_groups[0].update(max_iter=n, max_eval=int(n * 1.25))
        lb.step(closure)
        done += n
        tc = now()
        log(dict(phase="lbfgs", step=args.steps + done, train_time=adam_time + tc - t1, err_u=monitor_err(model), **parts))
        t1 += now() - tc
    train_time = adam_time + now() - t1
else:
    train_time = adam_time

# evaluation on all 64^3 cells
F = pinn.predict_fields(model, r_all)
shape = (pinn.N, pinn.N, pinn.N, 3)
u_pred = F["u"].reshape(shape)
perA, perU = pinn.periodicity_errors(model)
metrics = dict(
    err_u=pinn.rel(F["u"], u_all),
    poisson_residual=pinn.rel(-F["lapA"], w.reshape(-1, 3)),
    gauge_residual=float(np.linalg.norm(F["divA"]) / np.linalg.norm(F["u"])),
    vorticity_error=pinn.rel(F["curlu"], w.reshape(-1, 3)),
    periodicity_A=perA, periodicity_u=perU,
    train_time_s=round(train_time, 1), n_params=sum(q.numel() for q in model.parameters()),
    before_lbfgs=before, args=vars(args))
print(f"\nerr_u {metrics['err_u']:.4f}  Poisson {metrics['poisson_residual']:.4f}  gauge "
      f"{metrics['gauge_residual']:.4f}  vorticity {metrics['vorticity_error']:.4f}  "
      f"periodicity A {perA:.2e}  u {perU:.2e}  time {train_time:.0f}s")
with open(os.path.join(out, "metrics.json"), "w") as f:
    json.dump(dict(metrics=metrics, history=history), f, indent=2)
np.savez_compressed(os.path.join(out, "fields.npz"), u=u_pred.astype(np.float32))
torch.save(model.state_dict(), os.path.join(out, "model.pt"))
pinn.slice_plot(u_of, u_pred, f"{args.name}: velocity error {100 * metrics['err_u']:.1f}%",
               os.path.join(out, "slices.png"))
print(f"Saved results in {out}/")
