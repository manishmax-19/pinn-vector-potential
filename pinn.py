"""Shared code for both parts: settings, derivatives, the analytical case (Part A),
the periodic box (Part B) and the checks.

  python pinn.py      # checks of the analytical case
"""
import math
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# settings for Part A

# Gaussian test case from 4.7. sigma and gamma must not all be equal, otherwise u = 0.
# Smaller sigma makes the boundary condition more accurate but is harder to learn:
#   (0.1, 0.13, 0.17) -> ~11% best possible velocity error
#   (0.075, 0.1, 0.125) -> ~4%
#   (0.05, 0.065, 0.08) -> ~1%
SIGMA = (0.1, 0.13, 0.17)
if os.environ.get("PINN_SIGMA"):              # e.g. PINN_SIGMA=0.1,0.13,0.17
    SIGMA = tuple(float(v) for v in os.environ["PINN_SIGMA"].split(","))

GAMMA = (1.0, 2.0, 3.0)

# The formula in the task is centred at the origin (a corner of the cube), so we move it to the middle.
CENTER = (0.5, 0.5, 0.5)

DOMAIN = (0.0, 1.0)

# "dirichlet" (A = 0), "neumann" (dA/dn = 0) or "none"
BC_TYPE = "dirichlet"

HIDDEN_LAYERS = 4
NEURONS = 64
ACTIVATION = "tanh"   # tanh, sin, gelu, silu

N_INTERIOR = 4000
N_BOUNDARY = 1500
FOCUS = 0.5               # share of points placed near the Gaussian
RESAMPLE_EVERY = 0        # 0 = fixed points
LAMBDA_PDE, LAMBDA_BC, LAMBDA_DIV = 1.0, 1.0, 1.0
ADAM_STEPS = 5000
ADAM_LR = 1e-3
LBFGS_STEPS = 500         # 0 to skip

SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32


# derivatives with autograd, all fields are (N, 3)

def grad(f, r):
    return torch.autograd.grad(f, r, grad_outputs=torch.ones_like(f), create_graph=True)[0]


def jacobian(F, r):
    # J[n, i, j] = dF_i/dx_j
    return torch.stack([grad(F[:, i], r) for i in range(3)], dim=1)


def div(F, r):
    J = jacobian(F, r)
    return J[:, 0, 0] + J[:, 1, 1] + J[:, 2, 2]


def curl(F, r):
    J = jacobian(F, r)
    return torch.stack([J[:, 2, 1] - J[:, 1, 2],
                        J[:, 0, 2] - J[:, 2, 0],
                        J[:, 1, 0] - J[:, 0, 1]], dim=1)


def laplacian(F, r):
    out = []
    for i in range(3):
        g = grad(F[:, i], r)
        lap_i = sum(grad(g[:, j], r)[:, j] for j in range(3))
        out.append(lap_i)
    return torch.stack(out, dim=1)


# analytical case (4.7), moved to CENTER
# the 4.7 A is not divergence free, so the PINN finds another A with the same curl

sx, sy, sz = SIGMA
gx, gy, gz = GAMMA
cx, cy, cz = CENTER


def _local(r):
    return r[:, 0] - cx, r[:, 1] - cy, r[:, 2] - cz


def gaussian(r):
    x, y, z = _local(r)
    return torch.exp(-0.5 * (x**2 / sx**2 + y**2 / sy**2 + z**2 / sz**2))


def A_exact(r):
    x, y, z = _local(r)
    G = gaussian(r)
    return torch.stack([gx * x * G, gy * y * G, gz * z * G], dim=1)


def u_exact(r):
    x, y, z = _local(r)
    G = gaussian(r)
    return torch.stack([(gy / sz**2 - gz / sy**2) * y * z * G,
                        (gz / sx**2 - gx / sz**2) * x * z * G,
                        (gx / sy**2 - gy / sx**2) * x * y * G], dim=1)


def omega_exact(r):
    # source term w = curl u, r needs requires_grad
    return curl(u_exact(r), r)


# sampling

LO, HI = DOMAIN


def sample_interior(n, focus=FOCUS):
    # part of the points around the Gaussian (std 2 sigma), the rest uniform
    n_focus = int(focus * n)
    r_uni = LO + (HI - LO) * torch.rand(n - n_focus, 3, device=DEVICE, dtype=DTYPE)
    c = torch.tensor(CENTER, device=DEVICE, dtype=DTYPE)
    s = 2 * torch.tensor(SIGMA, device=DEVICE, dtype=DTYPE)
    r_foc = (c + s * torch.randn(n_focus, 3, device=DEVICE, dtype=DTYPE)).clamp(LO, HI)
    return torch.cat([r_uni, r_foc]).requires_grad_(True)


def sample_boundary(n, return_normals=False):
    r = LO + (HI - LO) * torch.rand(n, 3, device=DEVICE, dtype=DTYPE)
    face = torch.randint(0, 6, (n,), device=DEVICE)
    axis = face // 2
    lower = face % 2 == 0
    r[torch.arange(n), axis] = torch.where(lower, LO, HI).to(DTYPE)
    r.requires_grad_(True)
    if not return_normals:
        return r
    normals = torch.zeros(n, 3, device=DEVICE, dtype=DTYPE)
    normals[torch.arange(n), axis] = torch.where(lower, -1.0, 1.0).to(DTYPE)
    return r, normals


def grid(n_per_axis):
    t = torch.linspace(LO, HI, n_per_axis, device=DEVICE, dtype=DTYPE)
    X, Y, Z = torch.meshgrid(t, t, t, indexing="ij")
    r = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=1)
    return r.requires_grad_(True)


# network

class Sin(nn.Module):
    def forward(self, x):
        return torch.sin(x)


ACTIVATIONS = {"tanh": nn.Tanh, "sin": Sin, "gelu": nn.GELU, "silu": nn.SiLU}


class PINN(nn.Module):
    def __init__(self, hidden_layers=4, neurons=64, activation="tanh"):
        super().__init__()
        act = ACTIVATIONS[activation]
        layers, n_in = [], 3
        for _ in range(hidden_layers):
            layers += [nn.Linear(n_in, neurons), act()]
            n_in = neurons
        layers.append(nn.Linear(n_in, 3))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        self.lo, self.hi = DOMAIN

    def forward(self, r):
        r_scaled = 2 * (r - self.lo) / (self.hi - self.lo) - 1   # to [-1, 1]
        return self.net(r_scaled)


# evaluation

def rel_l2(a, b):
    return (torch.linalg.norm(a - b) / torch.linalg.norm(b)).item()


def evaluate(model, out_dir, n=60, chunk=8000):
    r_all = grid(n).detach()
    A_p, u_p, divA, res, A_e, u_e, w_e = [], [], [], [], [], [], []
    for i in range(0, len(r_all), chunk):
        r = r_all[i:i + chunk].clone().requires_grad_(True)
        A = model(r)
        A_p.append(A.detach()); u_p.append(curl(A, r).detach())
        divA.append(div(A, r).detach()); res.append(laplacian(A, r).detach())
        A_e.append(A_exact(r).detach()); u_e.append(u_exact(r).detach())
        w_e.append(omega_exact(r).detach())
    A_p, u_p, divA, lapA = map(torch.cat, (A_p, u_p, divA, res))
    A_e, u_e, w_e = map(torch.cat, (A_e, u_e, w_e))

    m = dict(
        err_u=rel_l2(u_p, u_e),                       # main result
        diff_A=rel_l2(A_p, A_e),                      # not an error, different gauge
        poisson_residual=(torch.linalg.norm(lapA + w_e) / torch.linalg.norm(w_e)).item(),
        div_A_rms=divA.pow(2).mean().sqrt().item(),
    )
    print(f"\nerror u = {m['err_u']:.3e}   (A vs 4.7, gauge so not an error: {m['diff_A']:.2f})   "
          f"Poisson residual = {m['poisson_residual']:.3e}   rms div A = {m['div_A_rms']:.3e}")

    # slices through the middle (z index n//2)
    lo, hi = DOMAIN
    k = n // 2
    sl = lambda f: f.reshape(n, n, n)[:, :, k].cpu().T
    rows = [("|A|", torch.linalg.norm(A_e, dim=1), torch.linalg.norm(A_p, dim=1)),
            ("|u|", torch.linalg.norm(u_e, dim=1), torch.linalg.norm(u_p, dim=1))]
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    for i, (name, ex, pr) in enumerate(rows):
        for j, (title, f) in enumerate([("exact", ex), ("PINN", pr), ("|error|", (pr - ex).abs())]):
            im = ax[i, j].imshow(sl(f), origin="lower", extent=[lo, hi, lo, hi], cmap="viridis")
            ax[i, j].set_title(f"{name} {title}")
            fig.colorbar(im, ax=ax[i, j])
    fig.suptitle(f"Slice z = {lo + (hi - lo) * k / (n - 1):.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "slices.png"), dpi=110)
    plt.close(fig)
    return m


# Part B: periodic turbulent box (4.10)
# hard: the network gets (sin x, cos x, sin y, cos y, sin z, cos z), so it is periodic by construction
# soft: the network gets (x, y, z) and a penalty makes opposite faces match
# the OpenFOAM velocity is only used to check the result, never for training

L = 2 * math.pi
N = 64
H = L / N


def load_snapshot(data_dir, t):
    # arrays are (64, 64, 64, 3) in (x, y, z) order
    pos = np.load(f"{data_dir}/position.npy", allow_pickle=False)
    w = np.load(f"{data_dir}/vorticity_struct_{t}.npy", allow_pickle=False)
    u = np.load(f"{data_dir}/U_struct_{t}.npy", allow_pickle=False)
    return pos.astype(np.float32), w.astype(np.float32), u.astype(np.float32)


def wavenumbers():
    k = np.fft.fftfreq(N, d=H) * 2 * np.pi
    KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
    return KX, KY, KZ, KX**2 + KY**2 + KZ**2


def scales_from_vorticity(w):
    # loss scales from the vorticity spectrum: |k| u ~ w and |k|^2 A ~ w
    *_, K2 = wavenumbers()
    wh2 = np.sum(np.abs(np.fft.fftn(w, axes=(0, 1, 2))) ** 2, axis=-1) / N**6
    K2s = K2.copy(); K2s[0, 0, 0] = np.inf
    return dict(w2=float(np.mean(np.sum(w**2, -1))),
                g2=float(np.sum(wh2 / K2s)),            # div A, grad A, u
                a2=float(np.sum(wh2 / K2s**2)))          # A


def fft_reference(w):
    # solve -Lap A = w with FFT, then u = curl A. Best you can do on this grid.
    KX, KY, KZ, K2 = wavenumbers()
    wh = np.fft.fftn(w.astype(np.float64), axes=(0, 1, 2))
    K2s = K2.copy(); K2s[0, 0, 0] = 1.0
    Ah = wh / K2s[..., None]; Ah[0, 0, 0] = 0
    uh = np.stack([1j * KY * Ah[..., 2] - 1j * KZ * Ah[..., 1],
                   1j * KZ * Ah[..., 0] - 1j * KX * Ah[..., 2],
                   1j * KX * Ah[..., 1] - 1j * KY * Ah[..., 0]], -1)
    return np.real(np.fft.ifftn(uh, axes=(0, 1, 2))).astype(np.float32)


def energy_spectrum(u):
    # shell averaged E(k), k = 1..32
    KX, KY, KZ, K2 = wavenumbers()
    uh = np.fft.fftn(u.astype(np.float64), axes=(0, 1, 2)) / N**3
    e = 0.5 * np.sum(np.abs(uh) ** 2, axis=-1)
    shell = np.rint(np.sqrt(K2)).astype(int)
    E = np.bincount(shell.ravel(), weights=e.ravel())
    return np.arange(1, N // 2 + 1), E[1:N // 2 + 1]


class BoxPINN(nn.Module):
    def __init__(self, mode="hard", layers=5, neurons=128, activation="gelu", freqs=1):
        super().__init__()
        self.mode, self.freqs = mode, freqs
        act = ACTIVATIONS[activation]
        n_in = 6 * freqs if mode == "hard" else 3
        mods = []
        for _ in range(layers):
            mods += [nn.Linear(n_in, neurons), act()]
            n_in = neurons
        mods.append(nn.Linear(n_in, 3))
        self.net = nn.Sequential(*mods)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def features(self, r):
        if self.mode == "soft":
            return 2 * r / L - 1
        # sin/cos are part of the graph, so derivatives are still w.r.t. x, y, z
        feats = []
        for q in range(3):
            for k in range(1, self.freqs + 1):
                feats += [torch.sin(k * r[:, q:q + 1]), torch.cos(k * r[:, q:q + 1])]
        return torch.cat(feats, dim=1)

    def forward(self, r):
        return self.net(self.features(r))


def face_pairs(n, device, gen=None):
    # n points on face q = 0 and the matching points on q = 2 pi, for each direction
    pairs = []
    for q in range(3):
        r = L * torch.rand(n, 3, device=device, generator=gen)
        rm, rp = r.clone(), r.clone()
        rm[:, q], rp[:, q] = 0.0, L
        pairs.append((q, rm.requires_grad_(True), rp.requires_grad_(True)))
    return pairs


def periodicity_loss(model, pairs):
    # eq. (30), A and dA/dq on opposite faces, l = 2 pi
    total = 0.0
    for q, rm, rp in pairs:
        Am, Ap = model(rm), model(rp)
        dAm = torch.stack([grad(Am[:, i], rm)[:, q] for i in range(3)], dim=1)
        dAp = torch.stack([grad(Ap[:, i], rp)[:, q] for i in range(3)], dim=1)
        total = total + ((Ap - Am) ** 2).sum(1).mean() + L**2 * ((dAp - dAm) ** 2).sum(1).mean()
    return total / 3


def predict_fields(model, r_all, chunk=8192):
    out = {k: [] for k in ["A", "u", "divA", "lapA", "curlu"]}
    for i in range(0, len(r_all), chunk):
        r = r_all[i:i + chunk].clone().requires_grad_(True)
        A = model(r)
        u = curl(A, r)
        out["A"].append(A.detach()); out["u"].append(u.detach())
        out["divA"].append(div(A, r).detach()); out["lapA"].append(laplacian(A, r).detach())
        out["curlu"].append(curl(u, r).detach())
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def periodicity_errors(model, n=4096, seed=1234):
    # relative mismatch of A and u between opposite faces, on new points
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    dA, dU, sA, sU = [], [], [], []
    for q, rm, rp in face_pairs(n, dev, gen):
        Am, Ap = model(rm), model(rp)
        um, up = curl(Am, rm), curl(Ap, rp)
        dA.append(((Ap - Am) ** 2).sum(1).mean().item()); sA.append(0.5 * ((Ap**2).sum(1) + (Am**2).sum(1)).mean().item())
        dU.append(((up - um) ** 2).sum(1).mean().item()); sU.append(0.5 * ((up**2).sum(1) + (um**2).sum(1)).mean().item())
    return math.sqrt(sum(dA) / sum(sA)), math.sqrt(sum(dU) / sum(sU))


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def slice_plot(u_ref, u_pred, title, path, k=N // 2):
    # u_x and |u| at z index k: OpenFOAM, PINN, difference
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    ext = [0, L, 0, L]
    for row, (name, f) in enumerate([("u_x", lambda u: u[..., 0]), ("|u|", lambda u: np.linalg.norm(u, axis=-1))]):
        a, b = f(u_ref)[:, :, k].T, f(u_pred)[:, :, k].T
        lim = (min(a.min(), b.min()), max(a.max(), b.max()))
        for col, (t, img, kw) in enumerate([("OpenFOAM", a, dict(vmin=lim[0], vmax=lim[1])),
                                            ("PINN", b, dict(vmin=lim[0], vmax=lim[1])),
                                            ("|difference|", np.abs(b - a), {})]):
            im = ax[row, col].imshow(img, origin="lower", extent=ext, cmap="viridis", **kw)
            ax[row, col].set_title(f"{name} {t}")
            fig.colorbar(im, ax=ax[row, col])
    fig.suptitle(f"{title}   (slice z = {(k + 0.5) * H:.2f})")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# checks of the analytical solution and the derivative code

def checks():
    torch.manual_seed(SEED)
    os.makedirs("results", exist_ok=True)

    def rel(a, b):
        return (torch.linalg.norm(a - b) / torch.linalg.norm(b)).item()

    print(f"sigma = {SIGMA}, gamma = {GAMMA}, centre = {CENTER}, domain = {DOMAIN}^3\n")
    r = sample_interior(20000)

    A = A_exact(r)
    u = u_exact(r)
    w = omega_exact(r)

    print(f"1. curl(A) vs u formula      rel. error = {rel(curl(A, r), u):.2e}   (should be ~0)")

    du = div(u, r)
    print(f"2. div(u)                    max |div u| = {du.abs().max().item():.2e}   (should be ~0)")

    dA = div(A, r)
    print(f"3. div(A)                    max |div A| = {dA.abs().max().item():.2e}   (not zero: expected, 4.7 A is not in Coulomb gauge)")

    lapA = laplacian(A, r)
    print(f"4. Laplacian(A) + omega      rel. residual = {rel(lapA + w, w):.2e}   (not ~0 because div A != 0)")

    # curl(curl A) = grad(div A) - Lap A = omega
    print(f"5. grad(div A) - Lap(A) vs w rel. error = {rel(grad(dA, r) - lapA, w):.2e}   (should be ~0)")

    rb = sample_boundary(2000).detach()
    lo, hi = DOMAIN
    on_face = ((rb - lo).abs() < 1e-6) | ((rb - hi).abs() < 1e-6)
    print(f"6. boundary points on a face: {on_face.any(dim=1).float().mean().item()*100:.0f}%   (should be 100%)")

    # plot the exact fields through the centre
    n = 101
    rg = grid(n)
    zs = torch.linspace(lo, hi, n)
    k = int(torch.argmin((zs - CENTER[2]).abs()))
    fields = {
        "|u|": torch.linalg.norm(u_exact(rg), dim=1),
        "|omega|": torch.linalg.norm(omega_exact(rg), dim=1),
        "div A": div(A_exact(rg), rg),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, f) in zip(axes, fields.items()):
        img = f.detach().reshape(n, n, n)[:, :, k].cpu().T
        im = ax.imshow(img, origin="lower", extent=[lo, hi, lo, hi], cmap="viridis")
        ax.set_title(f"{name} at z = {zs[k]:.2f}")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig("results/phase1_exact_fields.png", dpi=120)
    print("\nSaved plot: results/phase1_exact_fields.png")


if __name__ == "__main__":
    checks()
