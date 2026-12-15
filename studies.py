"""Studies of section 4.9.

  python studies.py              # all studies (~1 h on a Colab T4)
  python studies.py --study 1    # one study (1, 2, 3 or 4)
  python studies.py --quick      # tiny runs to test the code

  python studies.py --analyze  # tables and plots in results/studies/

Finished runs are skipped, so it can be restarted after a disconnect.
"""
import argparse, json, math, os, subprocess, sys, time
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pinn
from pinn import PINN, omega_exact, laplacian, div, sample_interior, sample_boundary

# base settings, each run changes one thing
BASE = ["--bc", "dirichlet", "--adam_steps", "3000", "--lbfgs_steps", "300",
        "--n_interior", "4000", "--n_boundary", "1500", "--eval_every", "100"]
QUICK = ["--adam_steps", "30", "--lbfgs_steps", "3", "--n_boundary", "100",
         "--eval_every", "10", "--eval_n", "10"]
OUT = "results/studies"
TARGETS = (0.30, 0.15)   # error levels for "time to reach"


def study1():
    # divergence penalty
    runs = []
    for lam in ["0", "0.1", "1", "10"]:
        runs.append((f"s1_dirichlet_div{lam}", ["--bc", "dirichlet", "--lambda_div", lam]))
    for lam in ["0", "1"]:
        runs.append((f"s1_neumann_div{lam}", ["--bc", "neumann", "--lambda_div", lam]))
    return runs


def study2():
    # activation, then width and depth
    runs = [(f"s2_act_{a}", ["--activation", a]) for a in ["tanh", "sin", "gelu", "silu"]]
    for layers, neurons in [(4, 128), (6, 64), (6, 128)]:
        runs.append((f"s2_size_{layers}x{neurons}", ["--layers", str(layers), "--neurons", str(neurons)]))
    return runs


def study3():
    # number of collocation points, fixed vs resampled
    runs = [(f"s3_nf{n}_fixed", ["--n_interior", str(n)]) for n in [500, 1000, 2000, 4000, 8000, 16000]]
    runs += [(f"s3_nf{n}_resample", ["--n_interior", str(n), "--resample_every", "250"])
             for n in [500, 1000, 2000, 4000]]
    return runs


STUDIES = {1: study1, 2: study2, 3: study3}


# Study 4b: how much of a step is the Laplacian?
# Time a step with and without it and take the difference.

def now():
    if pinn.DEVICE == "cuda":
        torch.cuda.synchronize()
    return time.time()


def time_step(model, opt, rf, rb, w, parts, repeats):
    def step():
        opt.zero_grad()
        A_f = model(rf)
        loss = (model(rb) ** 2).sum(dim=1).mean()
        if "first" in parts:
            loss = loss + (div(A_f, rf) ** 2).mean()
        if "second" in parts:
            loss = loss + ((laplacian(A_f, rf) + w) ** 2).sum(dim=1).mean()
        if parts == ():
            loss = loss + (A_f ** 2).mean()
        loss.backward()
        opt.step()
    for _ in range(5):          # warm-up
        step()
    t = now()
    for _ in range(repeats):
        step()
    return (now() - t) / repeats


def profile(quick=False, layers=pinn.HIDDEN_LAYERS, neurons=pinn.NEURONS):
    n_points_list, repeats = ((200, 500), 2) if quick else ((1000, 4000, 16000), 20)
    torch.manual_seed(pinn.SEED)
    rows = []
    for n in n_points_list:
        model = PINN(layers, neurons, pinn.ACTIVATION).to(pinn.DEVICE)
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
        json.dump(dict(device=pinn.DEVICE, layers=layers, neurons=neurons, rows=rows), f, indent=2)
    print("Saved results/study4_cost/profile.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=int, choices=[1, 2, 3, 4], default=None)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--analyze", action="store_true", help="only build the tables and plots")
    a = p.parse_args()
    if a.analyze:
        analyze()
        return

    selected = [a.study] if a.study else [1, 2, 3, 4]
    runs = []
    for s in selected:
        if s in STUDIES:
            runs += STUDIES[s]()
    # study 4 reuses the error vs time logs of the runs above, plus the profile
    do_profile = 4 in selected

    for i, (name, extra) in enumerate(runs, 1):
        if os.path.exists(os.path.join("results", name, "metrics.json")):
            print(f"[{i}/{len(runs)}] {name}: already done, skipped")
            continue
        args = BASE + extra
        if a.quick:   # 40x fewer points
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


# tables and plots

def load(name):
    p = os.path.join("results", name, "metrics.json")
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def time_to(acc, target):
    for rec in acc or []:
        if rec["err_u"] <= target:
            return rec["train_time"]
    return None


def slope(pts, idx):
    # slope of log(error) vs log(N_f)
    if len(pts) < 2:
        return None
    xs = [math.log(p[0]) for p in pts]; ys = [math.log(p[idx]) for p in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def analyze():
    os.makedirs(OUT, exist_ok=True)
    lines = ["# Section 4.9: studies and ablations", "",
             "All runs: Dirichlet boundary (A = 0) unless stated, 3000 Adam + 300 L-BFGS steps, "
             "N_f = 4000, 4 x 64 tanh network. One setting changed at a time.", ""]

    # Study 1: divergence penalty
    s1 = [("dirichlet", lam) for lam in ["0", "0.1", "1", "10"]] + [("neumann", lam) for lam in ["0", "1"]]
    lines += ["## Study 1: with vs without the divergence penalty", "",
              "| Boundary | lambda_div | velocity error | rms div A | Poisson residual |", "|---|---|---|---|---|"]
    plot1 = {}
    for bc, lam in s1:
        d = load(f"s1_{bc}_div{lam}")
        if d:
            m = d["metrics"]
            lines.append(f"| {bc} | {lam} | {fmt(m['err_u'])} | {fmt(m['div_A_rms'])} | {fmt(m['poisson_residual'])} |")
            plot1.setdefault(bc, []).append((lam, m["err_u"], m["div_A_rms"]))
    if plot1:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for bc, vals in plot1.items():
            labels = [v[0] for v in vals]
            ax[0].plot(labels, [v[1] for v in vals], "o-", label=bc)
            ax[1].plot(labels, [v[2] for v in vals], "o-", label=bc)
        ax[0].set(xlabel="lambda_div", ylabel="relative velocity error", title="Velocity error")
        ax[1].set(xlabel="lambda_div", ylabel="rms of div A", title="Divergence of A", yscale="log")
        for a in ax:
            a.legend(); a.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{OUT}/study1_divergence.png", dpi=110); plt.close(fig)
    lines.append("")

    # Study 2: activation, width, depth
    s2 = [f"s2_act_{a}" for a in ["tanh", "sin", "gelu", "silu"]] + \
         [f"s2_size_{s}" for s in ["4x128", "6x64", "6x128"]]
    lines += ["## Study 2: activation function and network size", "",
              "| Run | velocity error | Poisson residual | training time [s] |", "|---|---|---|---|"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for name in s2:
        d = load(name)
        if not d:
            continue
        m = d["metrics"]
        label = name.replace("s2_act_", "").replace("s2_size_", "tanh ") + (" (4x64)" if "act" in name else "")
        lines.append(f"| {label} | {fmt(m['err_u'])} | {fmt(m['poisson_residual'])} | {fmt(m['train_time_s'], 0)} |")
        h = d["history"]
        ax[0].semilogy([r["step"] for r in h], [r["total"] for r in h], label=label)
        acc = d.get("acc_history") or []
        if acc:
            ax[1].semilogy([r["step"] for r in acc], [r["err_u"] for r in acc], label=label)
    ax[0].set(xlabel="step", ylabel="total loss", title="Training loss")
    ax[1].set(xlabel="step", ylabel="velocity error", title="Velocity error during training")
    for a in ax:
        a.legend(fontsize=8); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/study2_activation_size.png", dpi=110); plt.close(fig)
    lines.append("")

    # Study 3: number of collocation points
    lines += ["## Study 3: number of collocation points N_f and resampling", "",
              "| N_f | fixed: velocity error | fixed: Poisson residual | resampled: velocity error | resampled: Poisson residual |",
              "|---|---|---|---|---|"]
    data3 = {"fixed": [], "resample": []}
    for n in [500, 1000, 2000, 4000, 8000, 16000]:
        row = [str(n)]
        for kind in ["fixed", "resample"]:
            d = load(f"s3_nf{n}_{kind}")
            if d:
                m = d["metrics"]
                data3[kind].append((n, m["err_u"], m["poisson_residual"]))
                row += [fmt(m["err_u"]), fmt(m["poisson_residual"])]
            else:
                row += ["", ""]
        lines.append("| " + " | ".join(row) + " |")

    if data3["fixed"]:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for kind, mk in [("fixed", "o-"), ("resample", "s--")]:
            pts = data3[kind]
            if pts:
                ax.loglog([p[0] for p in pts], [p[1] for p in pts], mk, label=f"velocity error, {kind}")
                ax.loglog([p[0] for p in pts], [p[2] for p in pts], mk, alpha=0.5, label=f"Poisson residual, {kind}")
        ax.set(xlabel="number of collocation points N_f", ylabel="relative error", title="Error vs N_f (log-log)")
        ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
        fig.tight_layout(); fig.savefig(f"{OUT}/study3_collocation_loglog.png", dpi=110); plt.close(fig)
        lines += ["", f"Log-log slope, fixed points: velocity error {fmt(slope(data3['fixed'], 1), 2)}, "
                      f"Poisson residual {fmt(slope(data3['fixed'], 2), 2)} (negative = error drops as N_f grows)."]
    lines.append("")

    # Study 4: cost
    lines += ["## Study 4: cost", "", "### Time to reach a given velocity error", "",
              "| Run | " + " | ".join(f"time to {int(t * 100)}% [s]" for t in TARGETS) + " | total time [s] | final error |",
              "|---|" + "---|" * (len(TARGETS) + 2)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in s2 + [f"s3_nf{n}_fixed" for n in [1000, 4000, 16000]]:
        d = load(name)
        if not d or not d.get("acc_history"):
            continue
        acc = d["acc_history"]
        ts = [time_to(acc, t) for t in TARGETS]
        lines.append(f"| {name} | " + " | ".join(fmt(t, 0) for t in ts) +
                     f" | {fmt(d['metrics']['train_time_s'], 0)} | {fmt(d['metrics']['err_u'])} |")
        ax.semilogy([r["train_time"] for r in acc], [r["err_u"] for r in acc], label=name, lw=1)
    for t in TARGETS:
        ax.axhline(t, color="gray", ls=":", lw=1)
    ax.set(xlabel="training time [s] (checks excluded)", ylabel="velocity error", title="Accuracy vs wall-clock time")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/study4_time_to_accuracy.png", dpi=110); plt.close(fig)

    prof = "results/study4_cost/profile.json"
    if os.path.exists(prof):
        P = json.load(open(prof))
        lines += ["", f"### Share of a training step spent on second-order autodiff ({P['device']}, "
                      f"{P['layers']} x {P['neurons']} network)", "",
                  "| N_f | forward only [ms] | + 1st derivatives [ms] | full step with Laplacian [ms] | share of 2nd-order AD |",
                  "|---|---|---|---|---|"]
        for r in P["rows"]:
            lines.append(f"| {r['n_points']} | {r['t_forward_ms']:.1f} | {r['t_first_ms']:.1f} | "
                         f"{r['t_full_ms']:.1f} | {100 * r['frac_second']:.0f}% |")
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ns = [str(r["n_points"]) for r in P["rows"]]
        f = [r["t_forward_ms"] for r in P["rows"]]
        d1 = [r["t_first_ms"] - r["t_forward_ms"] for r in P["rows"]]
        d2 = [r["t_full_ms"] - r["t_first_ms"] for r in P["rows"]]
        ax.bar(ns, f, label="forward + boundary")
        ax.bar(ns, d1, bottom=f, label="1st derivatives (div A)", hatch="//")
        ax.bar(ns, d2, bottom=[a + b for a, b in zip(f, d1)], label="2nd derivatives (Laplacian)", hatch="..")
        ax.set(xlabel="N_f", ylabel="time per training step [ms]", title="Where the time goes")
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(f"{OUT}/study4_cost_breakdown.png", dpi=110); plt.close(fig)

    open(f"{OUT}/summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved tables to {OUT}/summary.md and plots to {OUT}/")


if __name__ == "__main__":
    if "--profile_only" in sys.argv:
        profile(quick="--quick" in sys.argv)
    else:
        main()
