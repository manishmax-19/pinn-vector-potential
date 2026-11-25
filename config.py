"""Shared settings. Change values here only, so both of you use the same setup."""
import os
import torch

# Gaussian test case (section 4.7). Supervisor: we may choose sigma and gamma.
# Width of the Gaussian in each direction. Must not all be equal (else u = 0).
# Trade-off (checked with an FFT solver, Gaussian centred in the unit cube):
#   sigma = (0.1, 0.13, 0.17)    -> best possible velocity error from the BC alone ~11%
#   sigma = (0.075, 0.1, 0.125)  -> ~4%
#   sigma = (0.05, 0.065, 0.08)  -> ~1%, but too sharp for a small PINN to learn quickly
# Smaller sigma = the field dies out before the walls, so A = 0 / dA/dn = 0 fits better,
# but the PINN needs more points, more steps and a GPU.
SIGMA = (0.1, 0.13, 0.17)
if os.environ.get("PINN_SIGMA"):              # optional override, e.g. PINN_SIGMA=0.1,0.13,0.17
    SIGMA = tuple(float(v) for v in os.environ["PINN_SIGMA"].split(","))

# Strength of each component of A. Must not all be equal.
GAMMA = (1.0, 2.0, 3.0)

# Centre of the Gaussian. The PDF formula is centred at the origin, which is a
# corner of the unit cube; there no boundary condition can work, so we shift it
# to the middle of the cube.
CENTER = (0.5, 0.5, 0.5)

# Computational domain [LO, HI]^3. Unit cube as in the PDF (section 4.6).
DOMAIN = (0.0, 1.0)

# Boundary condition (section 4.5, supervisor asked to test both, plus none):
#   "dirichlet" -> A = 0 on the faces
#   "neumann"   -> dA/dn = 0 on the faces
#   "none"      -> no boundary loss (underdetermined problem)
BC_TYPE = "dirichlet"

# Network (section 4.8.1)
HIDDEN_LAYERS = 4
NEURONS = 64
ACTIVATION = "tanh"   # tanh, sin, gelu, silu (Swish). Never relu.

# Training
N_INTERIOR = 4000         # collocation points N_f
N_BOUNDARY = 1500         # boundary points N_b
FOCUS = 0.5               # share of collocation points placed near the Gaussian (0 = all uniform)
RESAMPLE_EVERY = 0        # 0 = fixed points, e.g. 500 = new points every 500 steps
LAMBDA_PDE, LAMBDA_BC, LAMBDA_DIV = 1.0, 1.0, 1.0
ADAM_STEPS = 5000
ADAM_LR = 1e-3
LBFGS_STEPS = 500         # 0 to skip

SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32
