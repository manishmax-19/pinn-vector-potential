"""Core of the PINN project: derivatives, the analytical test case, sampling,
the network and the evaluation. Settings live in config.py."""
import os
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import SIGMA, GAMMA, CENTER, DOMAIN, DEVICE, DTYPE, FOCUS


# ----------------------------------------------------------------------------
# Derivatives with automatic differentiation
# ----------------------------------------------------------------------------

def grad(f, r):
    """Gradient of a scalar field f (N,) or (N,1). Returns (N, 3)."""
    return torch.autograd.grad(f, r, grad_outputs=torch.ones_like(f), create_graph=True)[0]


def jacobian(F, r):
    """J[n, i, j] = dF_i / dx_j. Returns (N, 3, 3)."""
    return torch.stack([grad(F[:, i], r) for i in range(3)], dim=1)


def div(F, r):
    """Divergence dFx/dx + dFy/dy + dFz/dz. Returns (N,)."""
    J = jacobian(F, r)
    return J[:, 0, 0] + J[:, 1, 1] + J[:, 2, 2]


def curl(F, r):
    """Curl (dFz/dy - dFy/dz, dFx/dz - dFz/dx, dFy/dx - dFx/dy). Returns (N, 3)."""
    J = jacobian(F, r)
    return torch.stack([J[:, 2, 1] - J[:, 1, 2],
                        J[:, 0, 2] - J[:, 2, 0],
                        J[:, 1, 0] - J[:, 0, 1]], dim=1)


def laplacian(F, r):
    """Vector Laplacian, applied to each component. Returns (N, 3)."""
    out = []
    for i in range(3):
        g = grad(F[:, i], r)                                   # (N, 3) first derivatives
        lap_i = sum(grad(g[:, j], r)[:, j] for j in range(3))  # d2/dx2 + d2/dy2 + d2/dz2
        out.append(lap_i)
    return torch.stack(out, dim=1)

# ----------------------------------------------------------------------------
# Analytical case, section 4.7, shifted to CENTER. The velocity u is the reference.
# The 4.7 A is not divergence free, so the Coulomb-gauge PINN finds a different A with the same curl.
# ----------------------------------------------------------------------------

sx, sy, sz = SIGMA
gx, gy, gz = GAMMA
cx, cy, cz = CENTER


def _local(r):
    return r[:, 0] - cx, r[:, 1] - cy, r[:, 2] - cz


def gaussian(r):
    x, y, z = _local(r)
    return torch.exp(-0.5 * (x**2 / sx**2 + y**2 / sy**2 + z**2 / sz**2))


def A_exact(r):
    """Vector potential from section 4.7 (not in Coulomb gauge). Returns (N, 3)."""
    x, y, z = _local(r)
    G = gaussian(r)
    return torch.stack([gx * x * G, gy * y * G, gz * z * G], dim=1)


def u_exact(r):
    """Analytical velocity from section 4.7, the reference solution. Returns (N, 3)."""
    x, y, z = _local(r)
    G = gaussian(r)
    return torch.stack([(gy / sz**2 - gz / sy**2) * y * z * G,
                        (gz / sx**2 - gx / sz**2) * x * z * G,
                        (gx / sy**2 - gy / sx**2) * x * y * G], dim=1)


def omega_exact(r):
    """Vorticity w = curl(u), computed with autodiff. This is the PINN source term.
    r must have requires_grad=True."""
    return curl(u_exact(r), r)

# ----------------------------------------------------------------------------
# Points: collocation points inside, boundary points on the 6 faces, regular grid for evaluation
# ----------------------------------------------------------------------------

LO, HI = DOMAIN


def sample_interior(n, focus=FOCUS):
    """n collocation points. A share `focus` is drawn from a normal distribution
    around the Gaussian centre (std = 2 sigma), the rest uniformly in the cube.
    This puts enough points where the vorticity is large."""
    n_focus = int(focus * n)
    r_uni = LO + (HI - LO) * torch.rand(n - n_focus, 3, device=DEVICE, dtype=DTYPE)
    c = torch.tensor(CENTER, device=DEVICE, dtype=DTYPE)
    s = 2 * torch.tensor(SIGMA, device=DEVICE, dtype=DTYPE)
    r_foc = (c + s * torch.randn(n_focus, 3, device=DEVICE, dtype=DTYPE)).clamp(LO, HI)
    return torch.cat([r_uni, r_foc]).requires_grad_(True)


def sample_boundary(n, return_normals=False):
    """n points spread evenly over the 6 faces.
    With return_normals=True also returns the outward unit normal at each point."""
    r = LO + (HI - LO) * torch.rand(n, 3, device=DEVICE, dtype=DTYPE)
    face = torch.randint(0, 6, (n,), device=DEVICE)  # 0..5
    axis = face // 2                                 # 0=x, 1=y, 2=z
    lower = face % 2 == 0                            # face at LO or at HI
    r[torch.arange(n), axis] = torch.where(lower, LO, HI).to(DTYPE)
    r.requires_grad_(True)
    if not return_normals:
        return r
    normals = torch.zeros(n, 3, device=DEVICE, dtype=DTYPE)
    normals[torch.arange(n), axis] = torch.where(lower, -1.0, 1.0).to(DTYPE)
    return r, normals


def grid(n_per_axis):
    """Regular test grid with n_per_axis^3 points, for evaluation and plots."""
    t = torch.linspace(LO, HI, n_per_axis, device=DEVICE, dtype=DTYPE)
    X, Y, Z = torch.meshgrid(t, t, t, indexing="ij")
    r = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=1)
    return r.requires_grad_(True)

# ----------------------------------------------------------------------------
# Network A_theta: R^3 -> R^3 (section 4.8.1)
# ----------------------------------------------------------------------------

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
        layers.append(nn.Linear(n_in, 3))        # linear output: Ax, Ay, Az
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        self.lo, self.hi = DOMAIN

    def forward(self, r):
        r_scaled = 2 * (r - self.lo) / (self.hi - self.lo) - 1   # map domain to [-1, 1]^3
        return self.net(r_scaled)

# ----------------------------------------------------------------------------
# Evaluation against the analytical solution
# ----------------------------------------------------------------------------

def rel_l2(a, b):
    return (torch.linalg.norm(a - b) / torch.linalg.norm(b)).item()


def evaluate(model, out_dir, n=60, chunk=8000):
    """Errors on an n^3 grid. Computed in chunks to save memory."""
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
        err_u=rel_l2(u_p, u_e),                       # MAIN METRIC: relative L2 error of u = curl A
        diff_A=rel_l2(A_p, A_e),                      # info only: A differs from 4.7 because of the gauge
        poisson_residual=(torch.linalg.norm(lapA + w_e) / torch.linalg.norm(w_e)).item(),  # ||Lap A + w|| / ||w||
        div_A_rms=divA.pow(2).mean().sqrt().item(),
    )
    print(f"\nerror u = {m['err_u']:.3e}   (A vs 4.7, gauge so not an error: {m['diff_A']:.2f})   "
          f"Poisson residual = {m['poisson_residual']:.3e}   rms div A = {m['div_A_rms']:.3e}")

    # Slice plots at the middle of the cube, z index n//2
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
