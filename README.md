# PINN for the Poisson equation for the vector potential

Software Lab, Uni Rostock, Topic 4. Supervisors: Hesam Tofighian, Nikolai Kornev.

A neural network A(x, y, z) is trained so that Laplacian(A) = -omega (plus the Coulomb
gauge div A = 0 and a boundary condition). The velocity u = curl(A) is compared with the
analytical velocity from section 4.7.

## Files

| File | What it does |
|---|---|
| `config.py` | all settings: sigma, gamma, domain, boundary condition, network, training |
| `pinn.py` | derivatives (autodiff), analytical case, point sampling, network, evaluation |
| `checks.py` | phase 1: checks of the analytical solution and of our tools |
| `train.py` | trains one PINN, saves errors, loss history and slice plots |
| `studies.py` | runs all section 4.9 studies (resumable) and the cost profile |
| `analyze.py` | turns the study results into tables and plots |
| `colab.ipynb` | runs everything on a Colab GPU with one click |

## Run

```
pip install -r requirements.txt
python checks.py
python train.py --name dirichlet --bc dirichlet      # also: --bc neumann, --bc none
python train.py --name best --activation gelu --bc dirichlet
python studies.py      # about 1 hour on a T4 GPU
python analyze.py      # tables and plots in results/studies/
```

Other options: `--lambda_div`, `--activation sin|gelu|silu`, `--layers`, `--neurons`,
`--n_interior`, `--resample_every`, `--adam_steps`, `--eval_every`. Use a GPU (Colab).

## Supervisor decisions (23.11.2026)

- The analytical **velocity** is the reference; the PINN's A may differ from the 4.7 A (gauge).
- Use the Coulomb gauge (div A = 0 penalty).
- Test Dirichlet (A = 0) and Neumann (dA/dn = 0), plus no boundary condition.
- We choose sigma and gamma.

## Our choices

- Gaussian centred at (0.5, 0.5, 0.5) instead of the corner, where no boundary condition works.
- sigma = (0.1, 0.13, 0.17), gamma = (1, 2, 3).
- Half the collocation points near the Gaussian (`FOCUS = 0.5`).
- L_pde divided by mean |omega|^2 so it does not swamp the other loss terms.

## Results (Colab T4)

| Run | Velocity error |
|---|---|
| tanh, Dirichlet | 9.5% |
| tanh, Neumann | 6.4% |
| tanh, no boundary condition | 97% (underdetermined) |
| **GELU, Dirichlet (best)** | **2.3%** |

Section 4.9 (3000 Adam + 300 L-BFGS steps, one setting changed at a time):
- GELU (3.3%) and Swish (3.9%) beat sin (8.3%) and tanh (14.2%); a bigger tanh network barely helps.
- Divergence penalty: clearly helps with Neumann (11.2% -> 8.0%); too large (10) hurts.
- More collocation points barely change the velocity error with tanh.
- Second derivatives take 76 to 82% of each training step.
