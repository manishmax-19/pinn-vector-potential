"""Phase 1: check the analytical solution and our tools before training.

  python checks.py
"""
import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import SIGMA, GAMMA, DOMAIN, SEED, CENTER
from pinn import (A_exact, u_exact, omega_exact, curl, div, laplacian, grad,
                  sample_interior, sample_boundary, grid)

torch.manual_seed(SEED)
os.makedirs("results", exist_ok=True)


def rel(a, b):
    """Relative L2 error ||a - b|| / ||b||."""
    return (torch.linalg.norm(a - b) / torch.linalg.norm(b)).item()


print(f"sigma = {SIGMA}, gamma = {GAMMA}, centre = {CENTER}, domain = {DOMAIN}^3\n")
r = sample_interior(20000)

A = A_exact(r)
u = u_exact(r)
w = omega_exact(r)

# Check 1: curl(A) must equal the velocity formula from the PDF
print(f"1. curl(A) vs u formula      rel. error = {rel(curl(A, r), u):.2e}   (should be ~0)")

# Check 2: the velocity must be divergence free (incompressible)
du = div(u, r)
print(f"2. div(u)                    max |div u| = {du.abs().max().item():.2e}   (should be ~0)")

# Check 3: is A divergence free? (needed for Laplacian(A) = -omega)
dA = div(A, r)
print(f"3. div(A)                    max |div A| = {dA.abs().max().item():.2e}   (not zero: expected, 4.7 A is not in Coulomb gauge)")

# Check 4: does the exact A satisfy the Poisson equation Laplacian(A) = -omega?
lapA = laplacian(A, r)
print(f"4. Laplacian(A) + omega      rel. residual = {rel(lapA + w, w):.2e}   (not ~0 because div A != 0)")

# Check 5: the full identity  curl(curl A) = grad(div A) - Laplacian(A) = omega
print(f"5. grad(div A) - Lap(A) vs w rel. error = {rel(grad(dA, r) - lapA, w):.2e}   (should be ~0)")

# Check 6: boundary points really lie on the faces
rb = sample_boundary(2000).detach()
lo, hi = DOMAIN
on_face = ((rb - lo).abs() < 1e-6) | ((rb - hi).abs() < 1e-6)
print(f"6. boundary points on a face: {on_face.any(dim=1).float().mean().item()*100:.0f}%   (should be 100%)")

# Plots on the slice through the Gaussian centre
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
