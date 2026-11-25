"""Train the PINN on the analytical case and compare with the exact velocity.

  python train.py --name dirichlet --bc dirichlet
  python train.py --name best --activation gelu --bc dirichlet

Saves model.pt, metrics.json and slices.png in results/<name>/.
"""
import argparse, json, os, time
import torch

import config as C
from pinn import (PINN, omega_exact, u_exact, laplacian, div, grad, curl,
                  sample_interior, sample_boundary, grid, evaluate)

p = argparse.ArgumentParser()
p.add_argument("--name", default="baseline")
p.add_argument("--layers", type=int, default=C.HIDDEN_LAYERS)
p.add_argument("--neurons", type=int, default=C.NEURONS)
p.add_argument("--activation", default=C.ACTIVATION)
p.add_argument("--n_interior", type=int, default=C.N_INTERIOR)
p.add_argument("--n_boundary", type=int, default=C.N_BOUNDARY)
p.add_argument("--focus", type=float, default=C.FOCUS)
p.add_argument("--resample_every", type=int, default=C.RESAMPLE_EVERY)
p.add_argument("--lambda_pde", type=float, default=C.LAMBDA_PDE)
p.add_argument("--lambda_bc", type=float, default=C.LAMBDA_BC)
p.add_argument("--lambda_div", type=float, default=C.LAMBDA_DIV)
p.add_argument("--adam_steps", type=int, default=C.ADAM_STEPS)
p.add_argument("--lbfgs_steps", type=int, default=C.LBFGS_STEPS)
p.add_argument("--no_normalize", action="store_true", help="do not divide L_pde by mean |w|^2")
p.add_argument("--bc", default=C.BC_TYPE, choices=["dirichlet", "neumann", "none"])
p.add_argument("--eval_every", type=int, default=0,
               help="every N steps log the velocity error (for study 4: time to accuracy)")
p.add_argument("--eval_n", type=int, default=25, help="grid points per axis for that quick check")
args = p.parse_args()

torch.manual_seed(C.SEED)
out_dir = os.path.join("results", args.name)
os.makedirs(out_dir, exist_ok=True)


def make_points():
    rf = sample_interior(args.n_interior, args.focus)
    rb, nb = sample_boundary(args.n_boundary, return_normals=True)
    w = omega_exact(rf).detach()                    # source term from the analytical u
    return rf, rb, w, nb


def boundary_loss(model, rb, nb):
    if args.bc == "none":
        return torch.zeros((), device=rb.device)
    A_b = model(rb)
    if args.bc == "dirichlet":                      # A = 0, eq. 18 with g = 0
        return (A_b ** 2).sum(dim=1).mean()
    # neumann: dA_i/dn = grad(A_i) . n = 0 for each component i
    dAdn = torch.stack([(grad(A_b[:, i], rb) * nb).sum(dim=1) for i in range(3)], dim=1)
    return (dAdn ** 2).sum(dim=1).mean()


# Scale of the source term. Dividing L_pde by it makes the PDE residual relative,
# so it does not swamp the boundary and divergence terms when |w| is large.
W2 = 1.0
if not args.no_normalize:
    W2 = (omega_exact(sample_interior(20000, args.focus)) ** 2).sum(dim=1).mean().item()


def losses(model, rf, rb, w, nb):
    A_f = model(rf)
    L_pde = ((laplacian(A_f, rf) + w) ** 2).sum(dim=1).mean() / W2   # eq. 17 (relative)
    L_bc = boundary_loss(model, rb, nb)                         # eq. 18
    L_div = (div(A_f, rf) ** 2).mean()                          # eq. 19, Coulomb gauge
    total = args.lambda_pde * L_pde + args.lambda_bc * L_bc + args.lambda_div * L_div
    return total, L_pde, L_bc, L_div


def now():
    """Wall-clock time. On a GPU wait for queued work first, so timings are honest."""
    if C.DEVICE == "cuda":
        torch.cuda.synchronize()
    return time.time()


# Fixed small grid for the quick velocity check during training (study 4)
if args.eval_every:
    r_ev = grid(args.eval_n).detach().clone().requires_grad_(True)
    u_ev = u_exact(r_ev).detach()


def quick_err_u(model):
    u_p = curl(model(r_ev), r_ev).detach()
    return (torch.linalg.norm(u_p - u_ev) / torch.linalg.norm(u_ev)).item()


model = PINN(args.layers, args.neurons, args.activation).to(C.DEVICE)
rf, rb, w, nb = make_points()
history = []      # loss values every 100 steps
acc_history = []  # (training time, velocity error), training time excludes the checks
t0 = now()
t_eval = 0.0      # time spent on the checks, subtracted from the training time

# Stage 1: Adam
opt = torch.optim.Adam(model.parameters(), lr=C.ADAM_LR)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.adam_steps // 3), gamma=0.3)
for step in range(1, args.adam_steps + 1):
    if args.resample_every and step % args.resample_every == 0:
        rf, rb, w, nb = make_points()
    opt.zero_grad()
    total, Lp, Lb, Ld = losses(model, rf, rb, w, nb)
    total.backward()
    opt.step(); sched.step()
    if args.eval_every and (step % args.eval_every == 0 or step == 1):
        te = now()
        acc_history.append(dict(step=step, train_time=te - t0 - t_eval, err_u=quick_err_u(model)))
        t_eval += now() - te
    if step % 100 == 0 or step == 1:
        rec = dict(step=step, time=now() - t0 - t_eval, total=total.item(),
                   pde=Lp.item(), bc=Lb.item(), div=Ld.item())
        history.append(rec)
        if step % 500 == 0 or step == 1:
            print(f"adam {step:6d}  loss {rec['total']:.3e}  pde {rec['pde']:.2e}  "
                  f"bc {rec['bc']:.2e}  div {rec['div']:.2e}  {rec['time']:.0f}s")

# Stage 2: L-BFGS fine tuning (full batch)
if args.lbfgs_steps > 0:
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=args.lbfgs_steps,
                              history_size=50, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        total = losses(model, rf, rb, w, nb)[0]
        total.backward()
        return total

    lbfgs.step(closure)
    total, Lp, Lb, Ld = losses(model, rf, rb, w, nb)
    history.append(dict(step=args.adam_steps + args.lbfgs_steps, time=now() - t0 - t_eval,
                        total=total.item(), pde=Lp.item(), bc=Lb.item(), div=Ld.item()))
    print(f"lbfgs done  loss {total.item():.3e}  pde {Lp.item():.2e}  bc {Lb.item():.2e}  div {Ld.item():.2e}")

train_time = now() - t0 - t_eval
if args.eval_every:
    acc_history.append(dict(step=args.adam_steps + args.lbfgs_steps, train_time=train_time,
                            err_u=quick_err_u(model)))
torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
metrics = evaluate(model, out_dir)
metrics.update(train_time_s=round(train_time, 1), args=vars(args))
with open(os.path.join(out_dir, "metrics.json"), "w") as f:
    json.dump(dict(metrics=metrics, history=history, acc_history=acc_history), f, indent=2)
print(f"\nTraining time {train_time:.0f}s. Results saved in {out_dir}/")
