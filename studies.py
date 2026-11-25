"""Section 4.9: run all studies and ablations.

  python studies.py              # all studies (about 1 hour on a Colab T4 GPU)
  python studies.py --study 1    # only one study (1, 2, 3 or 4)
  python studies.py --quick      # tiny runs, only to test that everything works

Runs that already have results/<name>/metrics.json are skipped, so after a Colab
disconnect just start it again. Afterwards: python analyze.py
"""
import argparse, json, os, subprocess, sys, time
import torch

import config as C
from pinn import PINN, omega_exact, laplacian, div, sample_interior, sample_boundary

# Shared settings for all study runs (one change at a time from this base)
BASE = ["--bc", "dirichlet", "--adam_steps", "3000", "--lbfgs_steps", "300",
        "--n_interior", "4000", "--n_boundary", "1500", "--eval_every", "100"]
QUICK = ["--adam_steps", "30", "--lbfgs_steps", "3", "--n_boundary", "100",
         "--eval_every", "10", "--eval_n", "10"]


def study1():
    """With vs without the divergence penalty."""
    runs = []
    for lam in ["0", "0.1", "1", "10"]:
        runs.append((f"s1_dirichlet_div{lam}", ["--bc", "dirichlet", "--lambda_div", lam]))
    for lam in ["0", "1"]:
        runs.append((f"s1_neumann_div{lam}", ["--bc", "neumann", "--lambda_div", lam]))
    return runs


def study2():
    """Activation function, then network width and depth (tanh)."""
    runs = [(f"s2_act_{a}", ["--activation", a]) for a in ["tanh", "sin", "gelu", "silu"]]
    for layers, neurons in [(4, 128), (6, 64), (6, 128)]:
        runs.append((f"s2_size_{layers}x{neurons}", ["--layers", str(layers), "--neurons", str(neurons)]))
    return runs


def study3():
    """Number of collocation points N_f, fixed points vs resampling."""
    runs = [(f"s3_nf{n}_fixed", ["--n_interior", str(n)]) for n in [500, 1000, 2000, 4000, 8000, 16000]]
    runs += [(f"s3_nf{n}_resample", ["--n_interior", str(n), "--resample_every", "250"])
             for n in [500, 1000, 2000, 4000]]
    return runs


STUDIES = {1: study1, 2: study2, 3: study3}



# ----------------------------------------------------------------------------
# Study 4b: share of a training step spent on second-order autodiff.
# Time a full step, then the same step without the Laplacian; the difference is its cost.
# ----------------------------------------------------------------------------

def now():
    if C.DEVICE == "cuda":
        torch.cuda.synchronize()
    return time.time()


def time_step(model, opt, rf, rb, w, parts, repeats):
    """Average time of one optimizer step that includes the given loss parts."""
    def step():
        opt.zero_grad()
        A_f = model(rf)
        loss = (model(rb) ** 2).sum(dim=1).mean()                       # boundary (no derivatives)
        if "first" in parts:
            loss = loss + (div(A_f, rf) ** 2).mean()                    # first derivatives
        if "second" in parts:
            loss = loss + ((laplacian(A_f, rf) + w) ** 2).sum(dim=1).mean()  # second derivatives
        if parts == ():
            loss = loss + (A_f ** 2).mean()                             # plain forward pass only
        loss.backward()
        opt.step()
    for _ in range(5):                                                  # warm-up
        step()
    t = now()
    for _ in range(repeats):
        step()
    return (now() - t) / repeats


def profile(quick=False, layers=C.HIDDEN_LAYERS, neurons=C.NEURONS):
    n_points_list, repeats = ((200, 500), 2) if quick else ((1000, 4000, 16000), 20)
    torch.manual_seed(C.SEED)
    rows = []
    for n in n_points_list:
        model = PINN(layers, neurons, C.ACTIVATION).to(C.DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        rf = sample_interior(n)
        rb = sample_boundary(max(n // 4, 100))
        w = omega_exact(rf).detach()
        t_fwd = time_step(model, opt, rf, rb, w, (), repeats)
        t_first = time_step(model, opt, rf, rb, w, ("first",), repeats)
        t_full = time_step(model, opt, rf, rb, w, ("first", "second"), repeats)
        row = dict(n_points=n, t_forward_ms=1000 * t_fwd, t_first_ms=1000 * t_first,
                   t_full_ms=1000 * t_full, frac_second=(t_full - t_first) / t_full)
        rows.append(row)
        print(f"N_f={n:6d}  forward only {row['t_forward_ms']:7.1f} ms   + 1st derivatives "
              f"{row['t_first_ms']:7.1f} ms   + 2nd derivatives (full step) {row['t_full_ms']:7.1f} ms"
              f"   -> share of 2nd-order AD: {100 * row['frac_second']:.0f}%")
    os.makedirs("results/study4_cost", exist_ok=True)
    with open("results/study4_cost/profile.json", "w") as f:
        json.dump(dict(device=C.DEVICE, layers=layers, neurons=neurons, rows=rows), f, indent=2)
    print("Saved results/study4_cost/profile.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=int, choices=[1, 2, 3, 4], default=None)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()

    selected = [a.study] if a.study else [1, 2, 3, 4]
    runs = []
    for s in selected:
        if s in STUDIES:
            runs += STUDIES[s]()
    # Study 4 (time to accuracy) uses the error-vs-time logs of all runs above,
    # plus the cost profile of second-order autodiff:
    do_profile = 4 in selected

    for i, (name, extra) in enumerate(runs, 1):
        if os.path.exists(os.path.join("results", name, "metrics.json")):
            print(f"[{i}/{len(runs)}] {name}: already done, skipped")
            continue
        args = BASE + extra
        if a.quick:   # tiny runs: fewer steps and 40x fewer points (order of N_f kept)
            args = [str(max(50, int(v) // 40)) if args[j - 1] == "--n_interior" else v
                    for j, v in enumerate(args)] + QUICK
        print(f"[{i}/{len(runs)}] {name}: {' '.join(extra)}", flush=True)
        r = subprocess.run([sys.executable, "train.py", "--name", name] + args,
                           capture_output=True, text=True)
        lines = (r.stdout + r.stderr).strip().splitlines()
        print("   " + (lines[-3] if len(lines) >= 3 else "\n".join(lines)), flush=True)
        if r.returncode != 0:
            print("   FAILED:\n" + "\n".join(lines[-15:]))

    if do_profile:
        print("Study 4: profiling the cost of second-order autodiff", flush=True)
        cmd = [sys.executable, "studies.py", "--profile_only"] + (["--quick"] if a.quick else [])
        subprocess.run(cmd)


if __name__ == "__main__":
    if "--profile_only" in sys.argv:
        profile(quick="--quick" in sys.argv)
    else:
        main()
