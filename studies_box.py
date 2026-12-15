"""Hard vs soft periodicity comparison (4.10), with tables and plots.

  python studies_box.py              # all runs, then the analysis
  python studies_box.py --analyze    # only tables and plots
  python studies_box.py --quick      # tiny runs to test the code

Finished runs with the same settings are skipped.
"""
import argparse, json, os, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pinn

STUDY = ["--steps", "5000"]   # same for every run (4.10.5)
RUNS = [
    ("hard", ["--mode", "hard"]),
    ("soft_lper0.001", ["--mode", "soft", "--lambda_per", "0.001"]),
    ("soft_lper0.01", ["--mode", "soft", "--lambda_per", "0.01"]),
    ("soft_lper0.1", ["--mode", "soft", "--lambda_per", "0.1"]),
    ("soft_lper1", ["--mode", "soft", "--lambda_per", "1"]),
    ("soft_lper10", ["--mode", "soft", "--lambda_per", "10"]),
    ("hard_freq4", ["--mode", "hard", "--freqs", "4"]),   # extra run, k = 1..4
]
QUICK = ["--steps", "20", "--batch", "512", "--n_pairs", "128", "--eval_every", "10",
         "--layers", "3", "--neurons", "32"]
OUT = "results_box/summary"


def run_all(quick, data, snapshot):
    for i, (name, extra) in enumerate(RUNS, 1):
        old = load(name)
        want_steps = int((QUICK if quick else STUDY)[1])
        if old and old["metrics"]["args"]["steps"] == want_steps and old["metrics"]["args"]["snapshot"] == snapshot:
            print(f"[{i}/{len(RUNS)}] {name}: already done, skipped"); continue
        if old:
            print(f"[{i}/{len(RUNS)}] {name}: earlier run had other settings, running it again")
        print(f"[{i}/{len(RUNS)}] {name}: {' '.join(extra)}", flush=True)
        cmd = [sys.executable, "train_box.py", "--name", name, "--data", data,
               "--snapshot", str(snapshot)] + STUDY + extra + (QUICK if quick else [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        lines = (r.stdout + r.stderr).strip().splitlines()
        print("   " + next((l for l in reversed(lines) if l.startswith("err_u")), lines[-1] if lines else ""), flush=True)
        if r.returncode != 0:
            print("   FAILED:\n" + "\n".join(lines[-15:]))


def load(name):
    p = f"results_box/{name}/metrics.json"
    return json.load(open(p)) if os.path.exists(p) else None


def finished_runs(snapshot):
    # every run for this snapshot, also the ones started from the web tool
    runs = []
    if os.path.isdir("results_box"):
        for n in sorted(os.listdir("results_box")):
            if n == "summary":
                continue
            d = load(n)
            if d and d["metrics"]["args"].get("snapshot") == snapshot:
                runs.append((n, d))
    return runs


def analyze(data, snapshot):
    os.makedirs(OUT, exist_ok=True)
    pos, w, u_of = pinn.load_snapshot(data, snapshot)
    u_fft = pinn.fft_reference(w)
    err_fft = pinn.rel(u_fft, u_of)
    done = finished_runs(snapshot)

    lines = ["# Section 4.10: hard vs soft periodicity", "",
             f"Snapshot t = {snapshot}. FFT spectral reference (not a PINN): velocity error {100 * err_fft:.2f}%.", "",
             "| Run | velocity error | Poisson residual | gauge residual | vorticity error | periodicity A | periodicity u | time [s] | parameters |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n, d in done:
        m = d["metrics"]
        lines.append(f"| {n} | {100 * m['err_u']:.1f}% | {100 * m['poisson_residual']:.1f}% | "
                     f"{100 * m['gauge_residual']:.1f}% | {100 * m['vorticity_error']:.1f}% | "
                     f"{m['periodicity_A']:.1e} | {m['periodicity_u']:.1e} | {m['train_time_s']:.0f} | {m['n_params']} |")

    # convergence
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for n, d in done:
        h = d["history"]
        ax[0].semilogy([r["step"] for r in h], [r["err_u"] for r in h], label=n)
        ax[1].semilogy([r["train_time"] for r in h], [r["err_u"] for r in h], label=n)
    for a, xl in zip(ax, ["training step", "training time [s]"]):
        a.axhline(err_fft, color="gray", ls=":", lw=1)
        a.set(xlabel=xl, ylabel="velocity error (monitoring subset)"); a.grid(alpha=0.3); a.legend(fontsize=8)
    ax[0].set_title("Convergence"); ax[1].set_title("Accuracy against wall-clock time")
    fig.tight_layout(); fig.savefig(f"{OUT}/convergence.png", dpi=110); plt.close(fig)

    # soft runs against lambda_per
    study_names = {n for n, _ in RUNS}
    soft = [(d["metrics"]["args"]["lambda_per"], d["metrics"]) for n, d in done
            if n in study_names and d["metrics"]["args"]["mode"] == "soft"]
    if soft:
        soft.sort()
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        lam = [s[0] for s in soft]
        ax[0].semilogx(lam, [100 * s[1]["err_u"] for s in soft], "o-", label="velocity error")
        ax[0].semilogx(lam, [100 * s[1]["poisson_residual"] for s in soft], "s--", label="Poisson residual")
        ax[0].set(xlabel="lambda_per", ylabel="%", title="Accuracy"); ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[1].loglog(lam, [s[1]["periodicity_A"] for s in soft], "o-", label="potential A")
        ax[1].loglog(lam, [s[1]["periodicity_u"] for s in soft], "s--", label="velocity u")
        ax[1].set(xlabel="lambda_per", ylabel="relative mismatch between faces", title="Periodicity error")
        ax[1].legend(); ax[1].grid(alpha=0.3, which="both")
        fig.tight_layout(); fig.savefig(f"{OUT}/lambda_per.png", dpi=110); plt.close(fig)

    # energy spectra
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    k, E = pinn.energy_spectrum(u_of); ax.loglog(k, E, "k-", lw=2.2, label="OpenFOAM")
    k, E = pinn.energy_spectrum(u_fft); ax.loglog(k, E, color="gray", ls=":", lw=2, label="FFT reference")
    fields = {}
    for n, d in done:
        fields[n] = np.load(f"results_box/{n}/fields.npz")["u"]
        k, E = pinn.energy_spectrum(fields[n]); ax.loglog(k, E, lw=1.2, label=n)
    ax.set(xlabel="wavenumber k", ylabel="E(k)", title="Kinetic energy spectrum"); ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/spectra.png", dpi=110); plt.close(fig)

    # u_x in the middle plane, best run of each kind
    show = [("OpenFOAM", u_of), ("FFT reference", u_fft)]
    groups = {"hard": lambda a: a["mode"] == "hard" and a["freqs"] == 1,
              "soft": lambda a: a["mode"] == "soft",
              "hard, more frequencies": lambda a: a["mode"] == "hard" and a["freqs"] > 1}
    for label, test in groups.items():
        cand = [(d["metrics"]["err_u"], n) for n, d in done if test(d["metrics"]["args"])]
        if cand:
            show.append((min(cand)[1], fields[min(cand)[1]]))
    kz = pinn.N // 2
    vmin, vmax = u_of[..., 0].min(), u_of[..., 0].max()
    fig, ax = plt.subplots(1, len(show), figsize=(3.6 * len(show), 3.6))
    for a, (n, u) in zip(np.atleast_1d(ax), show):
        im = a.imshow(u[:, :, kz, 0].T, origin="lower", extent=[0, pinn.L, 0, pinn.L], cmap="RdBu_r", vmin=vmin, vmax=vmax)
        a.set_title(n, fontsize=10); a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im, ax=np.atleast_1d(ax).tolist(), shrink=0.8, label="u_x")
    fig.savefig(f"{OUT}/planes_ux.png", dpi=110, bbox_inches="tight"); plt.close(fig)

    open(f"{OUT}/summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print(f"\nSaved tables and plots in {OUT}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--data", default="data_box64")
    p.add_argument("--snapshot", type=int, default=20)
    a = p.parse_args()
    if not a.analyze:
        run_all(a.quick, a.data, a.snapshot)
    analyze(a.data, a.snapshot)
