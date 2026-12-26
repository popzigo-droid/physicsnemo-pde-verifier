"""Reference numerical PDE solvers with stability checks and exact solutions.

All solvers are implemented in pure NumPy (float64) with zero external SciPy
dependency so they run identically in minimal CI, Kaggle, and PhysicsNeMo
environments.

Supported equations
-------------------
1. 1D Heat equation:        u_t = alpha * u_xx + f(x, t)   (Crank-Nicolson)
2. 1D Viscous Burgers:      u_t + (0.5 * u^2)_x = nu * u_xx + f(x, t) (RK4)
3. 2D Poisson equation:    -(u_xx + u_yy) = f(x, y)        (Red-Black SOR & FFT/DST)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

Array = np.ndarray
SourceFn1D = Callable[[Array, float], Array]
BoundaryFn = Callable[[float], float]


@dataclass(frozen=True)
class StabilityReport:
    """Linearized CFL / diffusion / Peclet stability assessment."""

    scheme: str
    cfl_number: float
    diffusion_number: float
    grid_peclet: float
    is_stable: bool
    advisory: str


@dataclass(frozen=True)
class Heat1DResult:
    """Output bundle from the 1D Crank-Nicolson heat solver."""

    x: Array
    t: Array
    u_history: Array
    dx: float
    dt: float
    alpha: float
    bc: str
    stability: StabilityReport


@dataclass(frozen=True)
class Burgers1DResult:
    """Output bundle from the 1D viscous Burgers RK4 solver."""

    x: Array
    t: Array
    u_history: Array
    dx: float
    dt: float
    nu: float
    bc: str
    formulation: str
    stability: StabilityReport


@dataclass(frozen=True)
class Poisson2DResult:
    """Output bundle from 2D Poisson solvers (SOR or spectral FFT/DST)."""

    x: Array
    y: Array
    u: Array
    rhs: Array
    dx: float
    dy: float
    bc: str
    method: str
    iterations: int
    converged: bool
    residual_l2: float
    sor_omega: Optional[float] = None


def _validate_uniform_grid(x: Array, name: str = "x") -> float:
    """Verify a 1D coordinate array is finite, strictly increasing, and uniform."""
    if x.ndim != 1 or x.size < 4:
        raise ValueError(f"{name} must be a 1D array with at least 4 points.")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} contains non-finite values.")
    diffs = np.diff(x)
    dx = float(np.mean(diffs))
    if dx <= 0.0:
        raise ValueError(f"{name} must be strictly increasing.")
    if np.max(np.abs(diffs - dx)) > 1e-9 * max(1.0, dx):
        raise ValueError(f"{name} must be uniformly spaced.")
    return dx


def check_heat_stability(
    dx: float,
    dt: float,
    alpha: float,
    scheme: str = "crank_nicolson",
) -> StabilityReport:
    """Assess diffusive stability for 1D heat time-stepping schemes."""
    if dx <= 0.0 or dt <= 0.0 or alpha < 0.0:
        raise ValueError("Require dx > 0, dt > 0, and alpha >= 0.")
    diff_num = float(alpha * dt / (dx * dx))
    scheme_key = scheme.lower()
    if scheme_key in {"crank_nicolson", "cn"}:
        if diff_num <= 0.5:
            advisory = "Unconditionally L2-stable; discrete maximum principle satisfied."
        elif diff_num <= 2.0:
            advisory = "Unconditionally L2-stable; mild oscillations possible on sharp fronts."
        else:
            advisory = "Unconditionally L2-stable; large r may damp phase or ring near discontinuities."
        return StabilityReport(
            scheme="crank_nicolson",
            cfl_number=0.0,
            diffusion_number=diff_num,
            grid_peclet=0.0,
            is_stable=True,
            advisory=advisory,
        )
    if scheme_key in {"ftcs", "explicit_euler"}:
        stable = diff_num <= 0.5 + 1e-12
        advisory = (
            "Within FTCS von Neumann stability bound (r <= 0.5)."
            if stable
            else f"UNSTABLE for explicit FTCS: r={diff_num:.4g} > 0.5."
        )
        return StabilityReport(
            scheme="ftcs",
            cfl_number=0.0,
            diffusion_number=diff_num,
            grid_peclet=0.0,
            is_stable=stable,
            advisory=advisory,
        )
    raise ValueError(f"Unknown heat scheme: {scheme!r}")


def check_burgers_stability(
    dx: float,
    dt: float,
    nu: float,
    max_abs_u: float,
) -> StabilityReport:
    """Assess linearized CFL, diffusive, and cell-Peclet bounds for RK4 central Burgers."""
    if dx <= 0.0 or dt <= 0.0 or nu < 0.0 or max_abs_u < 0.0:
        raise ValueError("Require dx > 0, dt > 0, nu >= 0, max_abs_u >= 0.")
    cfl = float(max_abs_u * dt / dx)
    diff_num = float(nu * dt / (dx * dx))
    peclet = float("inf") if (nu == 0.0 and max_abs_u > 0.0) else (
        0.0 if max_abs_u == 0.0 else float(max_abs_u * dx / nu)
    )
    # Classical RK4 stability limits for 2nd-order central differences:
    # pure advection imaginary axis limit: CFL <= 2*sqrt(2) ~= 2.828
    # pure diffusion real axis limit: 4*r <= 2.785 => r <= 0.696
    # Conservative combined envelope ensures wide safety margin for nonlinear steepening.
    combined = (cfl / 2.0) + (diff_num / 0.55)
    is_stable = bool(cfl <= 2.5 and diff_num <= 0.65 and combined <= 1.0 + 1e-12)
    notes = []
    if not is_stable:
        notes.append(
            f"UNSTABLE/MARGINAL RK4 step: CFL={cfl:.4g}, r={diff_num:.4g}, combined={combined:.4g}."
        )
    else:
        notes.append("Within conservative RK4 central advection-diffusion stability envelope.")
    if peclet > 2.0:
        notes.append(f"Cell Peclet Pe={peclet:.3g} > 2.0: refine dx to prevent dispersive wiggles.")
    return StabilityReport(
        scheme="rk4_central2",
        cfl_number=cfl,
        diffusion_number=diff_num,
        grid_peclet=peclet,
        is_stable=is_stable,
        advisory=" ".join(notes),
    )


def solve_tridiagonal(lower: Array, diag: Array, upper: Array, rhs: Array) -> Array:
    """Solve a tridiagonal linear system A x = rhs in O(n) via the Thomas algorithm.

    Parameters
    ----------
    lower : ndarray of shape (n-1,)
        Sub-diagonal entries.
    diag : ndarray of shape (n,)
        Main diagonal entries.
    upper : ndarray of shape (n-1,)
        Super-diagonal entries.
    rhs : ndarray of shape (n,)
        Right-hand side vector.
    """
    n = diag.size
    if lower.size != n - 1 or upper.size != n - 1 or rhs.size != n:
        raise ValueError("Incompatible tridiagonal array shapes.")
    c_prime = np.empty(n - 1, dtype=np.float64)
    d_prime = np.empty(n, dtype=np.float64)
    denom = float(diag[0])
    if abs(denom) < 1e-15:
        raise np.linalg.LinAlgError("Zero pivot encountered in Thomas algorithm.")
    c_prime[0] = float(upper[0]) / denom
    d_prime[0] = float(rhs[0]) / denom

    for i in range(1, n):
        a_i = float(lower[i - 1])
        denom = float(diag[i]) - a_i * c_prime[i - 1]
        if abs(denom) < 1e-15:
            raise np.linalg.LinAlgError(f"Zero pivot at row {i} in Thomas algorithm.")
        if i < n - 1:
            c_prime[i] = float(upper[i]) / denom
        d_prime[i] = (float(rhs[i]) - a_i * d_prime[i - 1]) / denom

    x = np.empty(n, dtype=np.float64)
    x[-1] = d_prime[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


def solve_cyclic_tridiagonal(
    lower_val: float,
    diag_val: float,
    upper_val: float,
    rhs: Array,
) -> Array:
    """Solve a constant-coefficient cyclic tridiagonal system via Sherman-Morrison."""
    n = rhs.size
    if n < 3:
        raise ValueError("Cyclic tridiagonal system requires n >= 3.")
    gamma = -diag_val
    diag = np.full(n, diag_val, dtype=np.float64)
    diag[0] -= gamma
    diag[-1] -= (upper_val * lower_val) / gamma
    lower = np.full(n - 1, lower_val, dtype=np.float64)
    upper = np.full(n - 1, upper_val, dtype=np.float64)

    u = np.zeros(n, dtype=np.float64)
    u[0] = gamma
    u[-1] = upper_val
    v = np.zeros(n, dtype=np.float64)
    v[0] = 1.0
    v[-1] = lower_val / gamma

    y = solve_tridiagonal(lower, diag, upper, rhs)
    z = solve_tridiagonal(lower, diag, upper, u)
    denom = 1.0 + float(np.dot(v, z))
    if abs(denom) < 1e-15:
        raise np.linalg.LinAlgError("Singular cyclic tridiagonal Sherman-Morrison update.")
    factor = float(np.dot(v, y)) / denom
    return y - factor * z


def solve_heat_1d_crank_nicolson(
    u0: Array,
    x: Array,
    alpha: float,
    dt: float,
    n_steps: int,
    bc: str = "dirichlet",
    left_bc: float = 0.0,
    right_bc: float = 0.0,
    source_fn: Optional[SourceFn1D] = None,
    left_bc_fn: Optional[BoundaryFn] = None,
    right_bc_fn: Optional[BoundaryFn] = None,
) -> Heat1DResult:
    """Solve the 1D heat equation u_t = alpha * u_xx + f(x, t) via Crank-Nicolson.

    Boundary conditions
    -------------------
    - ``"dirichlet"``: fixed endpoint values (``left_bc`` / ``right_bc`` or callables).
    - ``"neumann"``:   homogeneous zero-flux insulated walls (u_x = 0 via 2nd-order
                       ghost cells, conserving trapezoidal thermal mass exactly).
    - ``"periodic"``:  periodic domain where ``x`` uses ``endpoint=False``.
    """
    u0 = np.asarray(u0, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    dx = _validate_uniform_grid(x, "x")
    if u0.shape != x.shape:
        raise ValueError("u0 and x must have identical 1D shapes.")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1.")
    bc_key = bc.lower()
    if bc_key not in {"dirichlet", "neumann", "periodic"}:
        raise ValueError(f"Unsupported boundary condition: {bc!r}")

    stability = check_heat_stability(dx=dx, dt=dt, alpha=alpha, scheme="crank_nicolson")
    r = 0.5 * alpha * dt / (dx * dx)
    n = x.size
    t = np.linspace(0.0, n_steps * dt, n_steps + 1, dtype=np.float64)
    history = np.empty((n_steps + 1, n), dtype=np.float64)
    history[0] = u0.copy()

    if bc_key == "dirichlet":
        m = n - 2
        lower = np.full(m - 1, -r, dtype=np.float64)
        diag = np.full(m, 1.0 + 2.0 * r, dtype=np.float64)
        upper = np.full(m - 1, -r, dtype=np.float64)
        for step in range(n_steps):
            t_n = float(t[step])
            t_np1 = float(t[step + 1])
            u_curr = history[step]
            l_n = float(left_bc_fn(t_n)) if left_bc_fn else float(left_bc)
            r_n = float(right_bc_fn(t_n)) if right_bc_fn else float(right_bc)
            l_np1 = float(left_bc_fn(t_np1)) if left_bc_fn else float(left_bc)
            r_np1 = float(right_bc_fn(t_np1)) if right_bc_fn else float(right_bc)
            rhs = (
                r * u_curr[:-2]
                + (1.0 - 2.0 * r) * u_curr[1:-1]
                + r * u_curr[2:]
            )
            if source_fn is not None:
                rhs += 0.5 * dt * (source_fn(x[1:-1], t_n) + source_fn(x[1:-1], t_np1))
            rhs[0] += r * l_np1
            rhs[-1] += r * r_np1
            u_next = np.empty(n, dtype=np.float64)
            u_next[0] = l_np1
            u_next[-1] = r_np1
            u_next[1:-1] = solve_tridiagonal(lower, diag, upper, rhs)
            history[step + 1] = u_next
    elif bc_key == "neumann":
        # 2nd-order zero-flux ghost cells: u_{-1} = u_1, u_{n} = u_{n-2}.
        # This operator is symmetric under trapezoidal inner product, guaranteeing
        # exact discrete conservation of int u dx = dx * (0.5*u_0 + sum u_i + 0.5*u_{n-1}).
        lower = np.full(n - 1, -r, dtype=np.float64)
        lower[-1] = -2.0 * r
        diag = np.full(n, 1.0 + 2.0 * r, dtype=np.float64)
        upper = np.full(n - 1, -r, dtype=np.float64)
        upper[0] = -2.0 * r
        for step in range(n_steps):
            t_n = float(t[step])
            t_np1 = float(t[step + 1])
            u_curr = history[step]
            rhs = np.empty(n, dtype=np.float64)
            rhs[0] = (1.0 - 2.0 * r) * u_curr[0] + 2.0 * r * u_curr[1]
            rhs[1:-1] = r * u_curr[:-2] + (1.0 - 2.0 * r) * u_curr[1:-1] + r * u_curr[2:]
            rhs[-1] = 2.0 * r * u_curr[-2] + (1.0 - 2.0 * r) * u_curr[-1]
            if source_fn is not None:
                rhs += 0.5 * dt * (source_fn(x, t_n) + source_fn(x, t_np1))
            history[step + 1] = solve_tridiagonal(lower, diag, upper, rhs)
    else:  # periodic
        for step in range(n_steps):
            t_n = float(t[step])
            t_np1 = float(t[step + 1])
            u_curr = history[step]
            rhs = (
                r * np.roll(u_curr, 1)
                + (1.0 - 2.0 * r) * u_curr
                + r * np.roll(u_curr, -1)
            )
            if source_fn is not None:
                rhs += 0.5 * dt * (source_fn(x, t_n) + source_fn(x, t_np1))
            history[step + 1] = solve_cyclic_tridiagonal(-r, 1.0 + 2.0 * r, -r, rhs)

    return Heat1DResult(
        x=x,
        t=t,
        u_history=history,
        dx=dx,
        dt=float(dt),
        alpha=float(alpha),
        bc=bc_key,
        stability=stability,
    )


def solve_burgers_1d_rk4(
    u0: Array,
    x: Array,
    nu: float,
    dt: float,
    n_steps: int,
    bc: str = "periodic",
    formulation: str = "conservative",
    left_bc: float = 0.0,
    right_bc: float = 0.0,
    left_bc_fn: Optional[BoundaryFn] = None,
    right_bc_fn: Optional[BoundaryFn] = None,
    source_fn: Optional[SourceFn1D] = None,
    enforce_stability: bool = False,
) -> Burgers1DResult:
    """Solve 1D viscous Burgers u_t + u u_x = nu u_xx + f(x, t) via classic RK4.

    Using ``formulation="conservative"`` evaluates the flux derivative
    ``d(0.5 * u^2)/dx`` via central differences, conserving discrete momentum
    ``sum(u) * dx`` to machine precision on periodic grids.
    """
    u0 = np.asarray(u0, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    dx = _validate_uniform_grid(x, "x")
    if u0.shape != x.shape:
        raise ValueError("u0 and x must have identical 1D shapes.")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1.")
    bc_key = bc.lower()
    form_key = formulation.lower()
    if bc_key not in {"periodic", "dirichlet"}:
        raise ValueError(f"Unsupported boundary condition: {bc!r}")
    if form_key not in {"conservative", "advective"}:
        raise ValueError(f"Unsupported Burgers formulation: {formulation!r}")

    stability = check_burgers_stability(
        dx=dx,
        dt=dt,
        nu=nu,
        max_abs_u=float(np.max(np.abs(u0))),
    )
    if enforce_stability and not stability.is_stable:
        raise ValueError(f"Burgers step failed stability gate: {stability.advisory}")

    inv_2dx = 1.0 / (2.0 * dx)
    inv_dx2 = 1.0 / (dx * dx)

    def _rhs(u: Array, t_val: float) -> Array:
        if bc_key == "periodic":
            u_l = np.roll(u, 1)
            u_r = np.roll(u, -1)
            if form_key == "conservative":
                adv = (0.5 * (u_r * u_r - u_l * u_l)) * inv_2dx
            else:
                adv = u * (u_r - u_l) * inv_2dx
            diff = nu * (u_r - 2.0 * u + u_l) * inv_dx2
            out = -adv + diff
            if source_fn is not None:
                out = out + source_fn(x, t_val)
            return out

        out = np.zeros_like(u)
        l_val = float(left_bc_fn(t_val)) if left_bc_fn else float(left_bc)
        r_val = float(right_bc_fn(t_val)) if right_bc_fn else float(right_bc)
        u_bc = u.copy()
        u_bc[0] = l_val
        u_bc[-1] = r_val
        u_l = u_bc[:-2]
        u_c = u_bc[1:-1]
        u_r = u_bc[2:]
        if form_key == "conservative":
            adv = (0.5 * (u_r * u_r - u_l * u_l)) * inv_2dx
        else:
            adv = u_c * (u_r - u_l) * inv_2dx
        diff = nu * (u_r - 2.0 * u_c + u_l) * inv_dx2
        out[1:-1] = -adv + diff
        if source_fn is not None:
            out[1:-1] += source_fn(x[1:-1], t_val)
        return out

    t = np.linspace(0.0, n_steps * dt, n_steps + 1, dtype=np.float64)
    history = np.empty((n_steps + 1, x.size), dtype=np.float64)
    history[0] = u0.copy()
    if bc_key == "dirichlet":
        history[0, 0] = float(left_bc_fn(0.0)) if left_bc_fn else float(left_bc)
        history[0, -1] = float(right_bc_fn(0.0)) if right_bc_fn else float(right_bc)

    u = history[0].copy()
    for step in range(n_steps):
        t_n = float(t[step])
        k1 = _rhs(u, t_n)
        k2 = _rhs(u + 0.5 * dt * k1, t_n + 0.5 * dt)
        k3 = _rhs(u + 0.5 * dt * k2, t_n + 0.5 * dt)
        k4 = _rhs(u + dt * k3, t_n + dt)
        u = u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if bc_key == "dirichlet":
            u[0] = float(left_bc_fn(t_n + dt)) if left_bc_fn else float(left_bc)
            u[-1] = float(right_bc_fn(t_n + dt)) if right_bc_fn else float(right_bc)
        if not np.all(np.isfinite(u)):
            raise FloatingPointError(f"Burgers solver diverged at step {step + 1}.")
        history[step + 1] = u

    max_u_all = float(np.max(np.abs(history)))
    stability = check_burgers_stability(dx=dx, dt=dt, nu=nu, max_abs_u=max_u_all)
    return Burgers1DResult(
        x=x,
        t=t,
        u_history=history,
        dx=dx,
        dt=float(dt),
        nu=float(nu),
        bc=bc_key,
        formulation=form_key,
        stability=stability,
    )


def _optimal_sor_omega(nx: int, ny: int, dx: float, dy: float) -> float:
    """Optimal Young SOR relaxation parameter for the 5-point Dirichlet Poisson operator."""
    dx2 = dx * dx
    dy2 = dy * dy
    rho_j = (
        dy2 * np.cos(np.pi / (nx - 1)) + dx2 * np.cos(np.pi / (ny - 1))
    ) / (dx2 + dy2)
    rho_j = float(np.clip(rho_j, 0.0, 0.999999))
    return float(2.0 / (1.0 + np.sqrt(1.0 - rho_j * rho_j)))


def solve_poisson_2d_sor(
    rhs: Array,
    dx: float,
    dy: float,
    u_init: Optional[Array] = None,
    omega: Optional[float] = None,
    tol: float = 1e-10,
    max_iter: int = 20000,
    bc: str = "dirichlet",
    check_every: int = 10,
) -> Poisson2DResult:
    """Solve 2D Poisson -(u_xx + u_yy) = rhs via vectorized Red-Black SOR.

    Parameters
    ----------
    rhs : ndarray of shape (nx, ny)
        Right-hand side source term f(x, y).
    dx, dy : float
        Uniform grid spacings along axes 0 and 1.
    u_init : ndarray, optional
        Initial field (boundary values are preserved for Dirichlet BCs).
    omega : float, optional
        Relaxation factor in (0, 2). ``omega=1.0`` reduces to Gauss-Seidel.
        If omitted, uses optimal SOR omega for Dirichlet grids.
    """
    rhs = np.asarray(rhs, dtype=np.float64)
    if rhs.ndim != 2 or min(rhs.shape) < 5:
        raise ValueError("rhs must be a 2D array with shape at least (5, 5).")
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("dx and dy must be strictly positive.")
    bc_key = bc.lower()
    if bc_key != "dirichlet":
        raise ValueError("SOR solver supports bc='dirichlet'; use FFT solver for periodic BCs.")

    nx, ny = rhs.shape
    u = np.zeros_like(rhs) if u_init is None else np.array(u_init, dtype=np.float64, copy=True)
    if u.shape != rhs.shape:
        raise ValueError("u_init and rhs must have identical shapes.")

    if omega is None:
        omega_val = _optimal_sor_omega(nx, ny, dx, dy)
    else:
        omega_val = float(omega)
        if not (0.0 < omega_val < 2.0):
            raise ValueError("SOR relaxation factor omega must lie in (0, 2).")

    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    denom = 2.0 * (inv_dx2 + inv_dy2)
    f_int = rhs[1:-1, 1:-1]
    rhs_norm = float(np.linalg.norm(f_int))
    scale = rhs_norm if rhs_norm > 1e-15 else 1.0

    ii, jj = np.indices((nx - 2, ny - 2))
    red = ((ii + jj) & 1) == 0
    black = ~red

    u_int = u[1:-1, 1:-1]
    converged = False
    res_l2 = float("inf")
    iters = 0

    for it in range(1, max_iter + 1):
        # Red sweep
        nbr = (
            (u[:-2, 1:-1] + u[2:, 1:-1]) * inv_dx2
            + (u[1:-1, :-2] + u[1:-1, 2:]) * inv_dy2
            + f_int
        ) / denom
        u_int[red] = (1.0 - omega_val) * u_int[red] + omega_val * nbr[red]

        # Black sweep
        nbr = (
            (u[:-2, 1:-1] + u[2:, 1:-1]) * inv_dx2
            + (u[1:-1, :-2] + u[1:-1, 2:]) * inv_dy2
            + f_int
        ) / denom
        u_int[black] = (1.0 - omega_val) * u_int[black] + omega_val * nbr[black]

        iters = it
        if it % check_every == 0 or it == max_iter:
            lap = (
                (u[:-2, 1:-1] - 2.0 * u_int + u[2:, 1:-1]) * inv_dx2
                + (u[1:-1, :-2] - 2.0 * u_int + u[1:-1, 2:]) * inv_dy2
            )
            res_l2 = float(np.linalg.norm(-lap - f_int))
            if res_l2 <= tol * scale:
                converged = True
                break

    x = np.arange(nx, dtype=np.float64) * dx
    y = np.arange(ny, dtype=np.float64) * dy
    method_name = "gauss_seidel_red_black" if abs(omega_val - 1.0) < 1e-12 else "sor_red_black"
    return Poisson2DResult(
        x=x,
        y=y,
        u=u,
        rhs=rhs,
        dx=float(dx),
        dy=float(dy),
        bc="dirichlet",
        method=method_name,
        iterations=iters,
        converged=converged,
        residual_l2=res_l2,
        sor_omega=omega_val,
    )


def _dst1_1d(arr: Array, axis: int = -1) -> Array:
    """Compute Type-I Discrete Sine Transform (unnormalized) via pure NumPy FFT."""
    a = np.moveaxis(arr, axis, -1)
    m = a.shape[-1]
    padded_shape = a.shape[:-1] + (2 * (m + 1),)
    padded = np.zeros(padded_shape, dtype=np.float64)
    padded[..., 1 : m + 1] = a
    padded[..., m + 2 :] = -a[..., ::-1]
    spec = np.fft.rfft(padded, axis=-1)
    out = -np.imag(spec[..., 1 : m + 1])
    return np.moveaxis(out, -1, axis)


def solve_poisson_2d_fft(
    rhs: Array,
    lx: float,
    ly: float,
    bc: str = "periodic",
    mode: str = "spectral",
) -> Poisson2DResult:
    """Solve 2D Poisson -(u_xx + u_yy) = rhs via FFT (periodic) or DST-I (Dirichlet).

    Parameters
    ----------
    rhs : ndarray of shape (nx, ny)
        Source term f(x, y). For ``bc="periodic"`` the mean is projected to zero.
    lx, ly : float
        Physical domain lengths along x and y.
    bc : {"periodic", "dirichlet"}
        Boundary condition type.
    mode : {"spectral", "discrete_fd"}
        For Dirichlet BCs, ``"discrete_fd"`` inverts the exact 5-point stencil
        eigenvalues; ``"spectral"`` uses continuous eigenvalues k_x^2 + k_y^2.
    """
    rhs = np.asarray(rhs, dtype=np.float64)
    if rhs.ndim != 2 or min(rhs.shape) < 4:
        raise ValueError("rhs must be a 2D array with shape at least (4, 4).")
    if lx <= 0.0 or ly <= 0.0:
        raise ValueError("Domain lengths lx and ly must be positive.")
    nx, ny = rhs.shape
    bc_key = bc.lower()
    mode_key = mode.lower()

    if bc_key == "periodic":
        dx = lx / nx
        dy = ly / ny
        rhs_zm = rhs - float(np.mean(rhs))
        kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)[:, None]
        ky = 2.0 * np.pi * np.fft.rfftfreq(ny, d=dy)[None, :]
        if mode_key == "discrete_fd":
            lam = (
                4.0 * np.sin(0.5 * kx * dx) ** 2 / (dx * dx)
                + 4.0 * np.sin(0.5 * ky * dy) ** 2 / (dy * dy)
            )
        else:
            lam = kx * kx + ky * ky
        f_hat = np.fft.rfft2(rhs_zm)
        u_hat = np.zeros_like(f_hat)
        nonzero = lam > 0.0
        u_hat[nonzero] = f_hat[nonzero] / lam[nonzero]
        u = np.fft.irfft2(u_hat, s=(nx, ny))
        lap = (
            (np.roll(u, 1, axis=0) - 2.0 * u + np.roll(u, -1, axis=0)) / (dx * dx)
            + (np.roll(u, 1, axis=1) - 2.0 * u + np.roll(u, -1, axis=1)) / (dy * dy)
        )
        res_l2 = float(np.linalg.norm(-lap - rhs_zm))
        return Poisson2DResult(
            x=np.linspace(0.0, lx, nx, endpoint=False),
            y=np.linspace(0.0, ly, ny, endpoint=False),
            u=u,
            rhs=rhs_zm,
            dx=float(dx),
            dy=float(dy),
            bc="periodic",
            method=f"fft_periodic_{mode_key}",
            iterations=1,
            converged=True,
            residual_l2=res_l2,
        )

    if bc_key == "dirichlet":
        dx = lx / (nx - 1)
        dy = ly / (ny - 1)
        f_int = rhs[1:-1, 1:-1]
        mx, my = f_int.shape
        f_hat = _dst1_1d(_dst1_1d(f_int, axis=0), axis=1)
        p = np.arange(1, mx + 1, dtype=np.float64)[:, None]
        q = np.arange(1, my + 1, dtype=np.float64)[None, :]
        if mode_key == "discrete_fd":
            lam = (
                4.0 * np.sin(0.5 * p * np.pi / (mx + 1)) ** 2 / (dx * dx)
                + 4.0 * np.sin(0.5 * q * np.pi / (my + 1)) ** 2 / (dy * dy)
            )
        else:
            lam = (p * np.pi / lx) ** 2 + (q * np.pi / ly) ** 2
        u_hat = f_hat / lam
        scale = 1.0 / (4.0 * (mx + 1) * (my + 1))
        u_int = _dst1_1d(_dst1_1d(u_hat, axis=0), axis=1) * scale
        u = np.zeros_like(rhs)
        u[1:-1, 1:-1] = u_int
        lap = (
            (u[:-2, 1:-1] - 2.0 * u_int + u[2:, 1:-1]) / (dx * dx)
            + (u[1:-1, :-2] - 2.0 * u_int + u[1:-1, 2:]) / (dy * dy)
        )
        res_l2 = float(np.linalg.norm(-lap - f_int))
        return Poisson2DResult(
            x=np.linspace(0.0, lx, nx),
            y=np.linspace(0.0, ly, ny),
            u=u,
            rhs=rhs,
            dx=float(dx),
            dy=float(dy),
            bc="dirichlet",
            method=f"dst1_dirichlet_{mode_key}",
            iterations=1,
            converged=True,
            residual_l2=res_l2,
        )

    raise ValueError(f"Unsupported Poisson boundary condition: {bc!r}")


# ---------------------------------------------------------------------------
# Exact analytical & manufactured solutions (MMS)
# ---------------------------------------------------------------------------


def exact_heat_1d_sine(
    x: Array,
    t: float,
    alpha: float,
    mode: int = 1,
    length: float = 1.0,
    amplitude: float = 1.0,
) -> Array:
    """Exact Dirichlet eigenmode u(x,t) = A sin(m*pi*x/L) exp(-alpha*(m*pi/L)^2*t)."""
    k = mode * np.pi / length
    return amplitude * np.sin(k * x) * np.exp(-alpha * k * k * t)


def exact_heat_1d_cosine_neumann(
    x: Array,
    t: float,
    alpha: float,
    mode: int = 1,
    length: float = 1.0,
    offset: float = 1.0,
    amplitude: float = 0.5,
) -> Array:
    """Exact insulated Neumann eigenmode with constant integral offset * L."""
    k = mode * np.pi / length
    return offset + amplitude * np.cos(k * x) * np.exp(-alpha * k * k * t)


def exact_heat_1d_mms(
    x: Array,
    t: float,
    length: float = 1.0,
    omega: float = 2.0 * np.pi,
) -> Array:
    """Manufactured solution u(x,t) = sin(pi*x/L) cos(omega*t) for 1D heat MMS."""
    return np.sin(np.pi * x / length) * np.cos(omega * t)


def source_heat_1d_mms(
    x: Array,
    t: float,
    alpha: float,
    length: float = 1.0,
    omega: float = 2.0 * np.pi,
) -> Array:
    """Forcing f = u_t - alpha u_xx corresponding to ``exact_heat_1d_mms``."""
    k = np.pi / length
    return np.sin(k * x) * (
        -omega * np.sin(omega * t) + alpha * k * k * np.cos(omega * t)
    )


def exact_burgers_1d_cole_hopf_wave(
    x: Array,
    t: float,
    nu: float,
    c0: float = 1.5,
    wave_number: int = 1,
) -> Array:
    """Exact smooth periodic Cole-Hopf solution of 1D viscous Burgers.

    Derived from phi(x,t) = c0 + cos(k x) exp(-nu k^2 t) with c0 > 1, which
    solves the linear heat equation phi_t = nu phi_xx. Then
    u(x,t) = -2 nu phi_x / phi solves u_t + u u_x = nu u_xx exactly.
    """
    if c0 <= 1.0:
        raise ValueError("c0 must be strictly > 1.0 to keep Cole-Hopf phi > 0.")
    decay = np.exp(-nu * (wave_number ** 2) * t)
    phi = c0 + np.cos(wave_number * x) * decay
    phi_x = -wave_number * np.sin(wave_number * x) * decay
    return -2.0 * nu * phi_x / phi


def exact_burgers_1d_mms(x: Array, t: float, length: float = 2.0 * np.pi) -> Array:
    """Smooth periodic manufactured solution u(x,t) = sin(2*pi*x/L) * exp(-0.2*t)."""
    return np.sin(2.0 * np.pi * x / length) * np.exp(-0.2 * t)


def source_burgers_1d_mms(
    x: Array,
    t: float,
    nu: float,
    length: float = 2.0 * np.pi,
) -> Array:
    """Forcing f = u_t + u u_x - nu u_xx for ``exact_burgers_1d_mms``."""
    k = 2.0 * np.pi / length
    e = np.exp(-0.2 * t)
    u = np.sin(k * x) * e
    u_t = -0.2 * u
    u_x = k * np.cos(k * x) * e
    u_xx = -(k * k) * u
    return u_t + u * u_x - nu * u_xx


def exact_poisson_2d_mms(
    x_grid: Array,
    y_grid: Array,
    lx: float = 1.0,
    ly: float = 1.0,
    mx: int = 1,
    my: int = 1,
) -> Array:
    """Exact homogeneous Dirichlet eigenmode sin(mx*pi*x/Lx) sin(my*pi*y/Ly)."""
    return np.sin(mx * np.pi * x_grid / lx) * np.sin(my * np.pi * y_grid / ly)


def rhs_poisson_2d_mms(
    x_grid: Array,
    y_grid: Array,
    lx: float = 1.0,
    ly: float = 1.0,
    mx: int = 1,
    my: int = 1,
) -> Array:
    """Right-hand side f = -(u_xx + u_yy) for ``exact_poisson_2d_mms``."""
    lam = (mx * np.pi / lx) ** 2 + (my * np.pi / ly) ** 2
    return lam * exact_poisson_2d_mms(x_grid, y_grid, lx=lx, ly=ly, mx=mx, my=my)


def exact_poisson_2d_periodic_mms(
    x_grid: Array,
    y_grid: Array,
    lx: float = 2.0 * np.pi,
    ly: float = 2.0 * np.pi,
    mx: int = 1,
    my: int = 2,
) -> Array:
    """Exact zero-mean periodic eigenmode cos(2*pi*mx*x/Lx) sin(2*pi*my*y/Ly)."""
    return (
        np.cos(2.0 * np.pi * mx * x_grid / lx)
        * np.sin(2.0 * np.pi * my * y_grid / ly)
    )


def rhs_poisson_2d_periodic_mms(
    x_grid: Array,
    y_grid: Array,
    lx: float = 2.0 * np.pi,
    ly: float = 2.0 * np.pi,
    mx: int = 1,
    my: int = 2,
) -> Array:
    """Right-hand side f = -(u_xx + u_yy) for ``exact_poisson_2d_periodic_mms``."""
    lam = (2.0 * np.pi * mx / lx) ** 2 + (2.0 * np.pi * my / ly) ** 2
    return lam * exact_poisson_2d_periodic_mms(
        x_grid, y_grid, lx=lx, ly=ly, mx=mx, my=my
    )


def empirical_convergence_order(spacings: list[float], errors: list[float]) -> Tuple[float, float]:
    """Fit log(err) = p * log(h) + c and return (slope_p, r_squared)."""
    h = np.asarray(spacings, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    if h.size < 2 or np.any(h <= 0.0) or np.any(e <= 0.0):
        raise ValueError("Need at least two strictly positive (spacing, error) pairs.")
    lx = np.log(h)
    ly = np.log(e)
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    return float(slope), float(r2)
