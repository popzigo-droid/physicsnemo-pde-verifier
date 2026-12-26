# physicsnemo-pde-verifier

Deterministic, MIT-licensed scientific verification toolkit combining **exact reference PDE solvers**, an **independent physical conservation & SI dimensional auditor**, and a **CPU-safe bridge for NVIDIA PhysicsNeMo 2.3.0 Fourier Neural Operators (`FNO`)** with a pure-NumPy spectral fallback.

Designed for reproducible PDE benchmarking, scientific ML competitions (e.g., engineering/physics harness evaluations), and offline CI environments where PyTorch or PhysicsNeMo may or may not be installed.

![PDE Grid Convergence & Conservation Residuals](results/pde_convergence_conservation.png)

## Key Features

- **Pure-NumPy Reference PDE Solvers (`pde_verifier/solvers.py`)** — zero SciPy dependency, `float64` precision:
  - **1D Heat Equation** (`u_t = alpha * u_xx + f(x, t)`) — Crank-Nicolson via $O(N)$ Thomas algorithm (Dirichlet with time-dependent boundaries, insulated 2nd-order ghost-cell Neumann) and Sherman-Morrison cyclic tridiagonal solver (periodic).
  - **1D Viscous Burgers Equation** (`u_t + (0.5 * u^2)_x = nu * u_xx + f(x, t)`) — classic RK4 with conservative central flux (and optional advective comparison), automatic CFL/diffusive/cell-Peclet checks, and closed-form **Cole-Hopf** exact periodic wave verification.
  - **2D Poisson Equation** (`-(u_xx + u_yy) = f(x, y)`) — vectorized Red-Black SOR / Gauss-Seidel (with optimal Young $\omega^*$) plus pure-NumPy spectral **FFT** (periodic) and **DST-I** (Dirichlet) solvers.
  - Built-in analytical & **Method of Manufactured Solutions (MMS)** forcing functions.
- **Independent Physics Verifier (`pde_verifier/conservation.py`)**:
  - Weighted $L^2$, $L_\infty$, relative $L^2$, RMSE, MAE, and $R^2$ error norms (with zero-reference and NaN guards).
  - Discrete PDE operator residuals for 1D Heat (Crank-Nicolson), 1D Burgers (midpoint conservative), and 2D Poisson (5-point stencil).
  - Mass and thermal energy conservation auditing ($\int u\,dx$ using boundary-appropriate Riemann/trapezoidal quadrature).
  - Monotonicity checks for $L^2$ dissipative energy, Boltzmann thermodynamic entropy ($-\int p \ln p\,dx$), and total variation (TVD).
  - Exact 7-base-unit **SI dimensional consistency** verifier (`kg, m, s, K, mol, A, cd`) covering `heat_1d`, `burgers_1d`, `poisson_2d`, and `navier_stokes_momentum`.
- **Dual-Backend FNO Surrogate Bridge (`pde_verifier/fno_surrogate.py`)**:
  - **Backend 1 (`physicsnemo_fno`)**: CPU-safe wrapper around `physicsnemo.models.fno.FNO` (v2.3.0) supporting 1D/2D fields, AdamW + CosineAnnealingLR, optional mass-conservation loss penalty, and strict CPU isolation (`CUDA_VISIBLE_DEVICES=-1`).
  - **Backend 2 (`numpy_spectral`)**: lightweight 73-parameter pure-NumPy 1D spectral operator lifting `[u, u^2, u_x]` into complex Fourier multipliers trained with analytic Parseval gradients and cosine-decayed Adam (runs in `<0.2 s` with zero PyTorch dependency).
  - **Mass-Preserving Projection**: reports both **raw** and **projected** conservation/energy metrics transparently so model drift is never masked.
- **Publication-Grade Plotting & CLI (`pde_verifier/benchmark_cli.py`, `pde_verifier/plotting.py`)**:
  - Emits `results/pde_benchmark_summary.json` and a crisp 2-panel `results/pde_convergence_conservation.png` using Matplotlib if installed, or a built-in 2× supersampled Pillow rasterizer.

## Verified Benchmark Results

All numbers below are reproduced directly from the checked-in JSON artifacts in [`results/`](results/).

### 1. Reference Solver Convergence & Conservation (`results/pde_benchmark_summary.json`)

| Solver / Check | Grid Sizes | Empirical Order $p$ ($R^2$) | Key Error / Conservation Metric |
| --- | --- | --- | --- |
| **1D Heat Crank-Nicolson** (Dirichlet sine) | 17, 33, 65, 129 | **2.000** (`0.99999999`) | Final rel. $L^2 = 1.24 \times 10^{-5}$ |
| **1D Heat Crank-Nicolson** (Insulated Neumann) | 65 | — | Max thermal mass drift **`1.221e-14`**; $L^2$ energy & Boltzmann entropy monotone |
| **1D Viscous Burgers RK4** (vs. Cole-Hopf exact) | 24, 48, 96, 192 | **1.969** (`0.999923`) | Final rel. $L^2 = 3.65 \times 10^{-5}$; conservative mass drift **`1.767e-16`** |
| **2D Poisson Red-Black SOR** (optimal $\omega^*$) | 17, 25, 33, 49 | **2.002** (`0.99999994`) | 80–250 iterations; final rel. $L^2 = 3.57 \times 10^{-4}$ |
| **2D Poisson Spectral FFT** (periodic) | $64 \times 64$ | Spectral | rel. $L^2 =$ **`9.340e-16`**, $L_\infty = 1.887 \times 10^{-15}$ |
| **2D Poisson DST-I** (Dirichlet discrete FD) | $33 \times 33$ | Direct | Relative residual **`7.199e-15`** |
| **SI Dimensional Audits** | 4 PDEs | — | **4 / 4 PASS** (`heat_1d`, `burgers_1d`, `poisson_2d`, `navier_stokes_momentum`) |

### 2. Real NVIDIA PhysicsNeMo 2.3.0 CPU-Only Training (`results/physicsnemo_cpu_verified.json`)

Executed with `CUDA_VISIBLE_DEVICES=-1` (`torch_cuda_available: false`, `gpu_vram_used_mb: 0`, `torch_num_threads: 4`), Python `3.12.10`, PyTorch `2.16.0+cpu`, `nvidia-physicsnemo 2.3.0`, NumPy `2.5.5` (total wall time: **`4.401 s`**):

| Benchmark | Model / Params | Epochs / CPU Time | `val_loss` Initial $\to$ Final | Rel. $L^2$ Final | Max Mass Drift (Raw $\to$ Projected) | $L^2$ Energy Monotone (Raw $\to$ Projected) |
| --- | --- | --- | --- | --- | --- | --- |
| **1D Heat** (`nx=64`, periodic) | `physicsnemo.models.fno.FNO` (`dim=1`, `13,289`) | 45 / `1.489 s` | `0.98108` $\to$ **`0.0003066`** (**`-99.969%`**) | **`0.0190`** (`1.90%`) | `0.03563` $\to$ **`0.0`** | `0.8125` $\to$ **`1.0`** (`16/16`) |
| **1D Viscous Burgers** (`nx=64`, periodic) | `physicsnemo.models.fno.FNO` (`dim=1`, `13,289`) | 55 / `1.455 s` | `0.53516` $\to$ **`0.0006589`** (**`-99.877%`**) | **`0.0356`** (`3.56%`) | `0.14013` $\to$ **`0.0`** | `0.5625` $\to$ **`1.0`** (`16/16`) |
| **2D Poisson Smoke** ($32 \times 32$) | `physicsnemo.models.fno.FNO` (`dim=2`, `132,081`) | Forward pass | `2.354 ms` CPU, finite output | FFT ref. `4.335e-16` | — | — |

> **Key empirical finding:** Even with an explicit mass-conservation loss term (`weight=0.25`), raw FNO outputs still exhibited `3.56%` (Heat) and `14.01%` (Burgers) peak mass drift and broke $L^2$ energy monotonicity on `3/16` and `7/16` validation samples. Applying the exact zero-mean projection layer reduced mass drift to machine precision (`0.0`) and restored **`16/16` (`100%`)** energy monotonicity on both PDEs.

### 3. Pure-NumPy Fallback Benchmark (`numpy_spectral`, `73` parameters, `60` epochs)

- **1D Heat:** `val_loss 1.22315` $\to$ `9.8037e-04` (`-99.92%`), raw drift `0.1003` $\to$ projected `2.10e-16`, post-projection mean rel. $L^2 = 3.53 \times 10^{-3}$, energy monotonicity `1.0` (`16/16`).
- **1D Burgers:** `val_loss 6.47645e-01` $\to$ `7.7492e-04` (`-99.88%`), raw drift `0.1498` $\to$ projected `2.55e-16`.

## Quick Start

```bash
# 1. Core install (NumPy + Pillow only)
pip install -e ".[dev]"

# Optional: enable NVIDIA PhysicsNeMo FNO backend (CPU or CUDA)
# pip install -e ".[physicsnemo]"

# Optional: use Matplotlib instead of built-in supersampled Pillow plotter
# pip install -e ".[plot]"

# 2. Run the 31-test verification suite
pytest -v

# 3. Run the deterministic solver + surrogate benchmark
python -m pde_verifier.benchmark_cli --output-dir results --backend auto --epochs 60 --seed 42

# 4. Run strict CPU-only NVIDIA PhysicsNeMo 2.3.0 verification
CUDA_VISIBLE_DEVICES=-1 python scripts/run_physicsnemo_cpu_check.py results/physicsnemo_cpu_verified.json
```

## Repository Structure

```text
physicsnemo-pde-verifier/
├── LICENSE
├── pyproject.toml
├── README.md
├── pde_verifier/
│   ├── __init__.py
│   ├── solvers.py              # 1D Heat CN, 1D Burgers RK4, 2D Poisson SOR/FFT/DST + MMS
│   ├── conservation.py         # Error norms, residuals, mass/energy/entropy & SI audits
│   ├── fno_surrogate.py        # PhysicsNeMo 2.3.0 FNO bridge + pure-NumPy spectral fallback
│   ├── plotting.py             # Matplotlib / 2x-supersampled Pillow 2-panel plotter
│   └── benchmark_cli.py        # Deterministic JSON + PNG benchmark CLI
├── scripts/
│   └── run_physicsnemo_cpu_check.py
├── tests/
│   └── test_pde_verifier.py    # 31 pytest unit & integration tests
└── results/
    ├── pde_benchmark_summary.json
    ├── pde_convergence_conservation.png
    └── physicsnemo_cpu_verified.json
```

## Test Status

- `pytest -v`: **31 passed** (`0` failed, Python 3.15.3 / NumPy 2.5.5).
- `python -m pde_verifier.benchmark_cli`: **`all_gates_passed=True`**.
- `scripts/run_physicsnemo_cpu_check.py` (strict `CUDA_VISIBLE_DEVICES=-1` with `nvidia-physicsnemo 2.3.0`): **`status=PASS`**.

## License

MIT License — see [`LICENSE`](LICENSE).
