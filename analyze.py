"""Section 4.9: build the tables and plots from the study runs.

Run after studies.py:  python analyze.py
Writes results/studies/summary.md and one PNG per study.
"""
import json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/studies"
TARGETS = (0.30, 0.15)   # velocity error levels for "time to reach a given accuracy"
os.makedirs(OUT, exist_ok=True)


def load(name):
    p = os.path.join("results", name, "metrics.json")
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def time_to(acc, target):
    """First training time at which the logged velocity error is at or below target."""
    for rec in acc or []:
        if rec["err_u"] <= target:
            return rec["train_time"]
    return None


lines = ["# Section 4.9: studies and ablations", "",
         "All runs: Dirichlet boundary (A = 0) unless stated, 3000 Adam + 300 L-BFGS steps, "
         "N_f = 4000, 4 x 64 tanh network. One setting changed at a time.", ""]

# ---------------- Study 1: divergence penalty ----------------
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

# ---------------- Study 2: activation, width, depth ----------------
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

# ---------------- Study 3: number of collocation points ----------------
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


def slope(pts, idx):
    """Least-squares slope of log(error) vs log(N_f): the convergence rate."""
    if len(pts) < 2:
        return None
    xs = [math.log(p[0]) for p in pts]; ys = [math.log(p[idx]) for p in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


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

# ---------------- Study 4: cost ----------------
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
