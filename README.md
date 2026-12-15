# PINN for the Poisson equation for the vector potential

Software Lab, Uni Rostock, Topic 4  
Manish Parmaj, Sai Nihal Kunchakurthy  
Supervisors: Hesam Tofighian, Prof. Nikolai Kornev

A network A(x, y, z) is trained so that ∇²A = −ω with div A = 0. The velocity is then u = curl A.
Part A uses an analytical Gaussian case (4.7 to 4.9), Part B the periodic OpenFOAM box (4.10).

## Files

| File | |
|---|---|
| `pinn.py` | shared code: settings, derivatives, analytical case, periodic box, checks |
| `train.py`, `studies.py` | Part A: one run, and the 4.9 studies with tables and plots |
| `train_box.py`, `studies_box.py` | Part B: one run (optional LBFGS), and the 4.10 comparison |
| `server.py`, `frontend/` | PINN Lab web tool (FastAPI + React) |
| `colab.ipynb` | Part A and Part B on a Colab GPU |
| `colab_tool.ipynb` | the web tool on a Colab GPU |

## Part A

```
pip install -r requirements.txt
python pinn.py                                      # checks
python train.py --name dirichlet --bc dirichlet     # or --bc neumann, --bc none
python train.py --name best --activation gelu --bc dirichlet
python studies.py
python studies.py --analyze
```

| Run | Velocity error |
|---|---|
| tanh, Dirichlet | 9.5% |
| tanh, Neumann | 6.4% |
| tanh, no boundary condition | 97% |
| GELU, Dirichlet | 2.3% |

The Gaussian is moved to the centre of the cube, σ = (0.1, 0.13, 0.17), γ = (1, 2, 3).

## Part B

The data (`data_box64/`, 64³ cells, t = 5, 10, 15, 20) is not in the repo.
Only the vorticity is used for training; the OpenFOAM velocity is only used to check the result.

```
python train_box.py --name hard --mode hard
python train_box.py --name soft --mode soft --lambda_per 0.01
python studies_box.py
python train_box.py --name hard_lbfgs --mode hard --steps 0 --init results_box/hard/model.pt --lbfgs 500
```

Results at t = 20 (5000 Adam steps each):

| Run | Velocity error |
|---|---|
| FFT reference | 0.84% |
| hard | 2.8% |
| hard, 4 frequencies | 3.3% |
| soft, λ_per = 0.01 | 11.2% |
| soft, λ_per = 1 | 93% |

LBFGS after Adam did not help here: the loss on its fixed points went down but the velocity
error went up (2.65% → 3.62%), so Adam alone is used.

## PINN Lab

```
python server.py --data data_box64.zip      # http://127.0.0.1:8000
```

Or open `colab_tool.ipynb` on a T4 GPU and run all cells.
