"""Independent physical verification suite for numerical and neural PDE fields.

Checks performed independently of any solver or neural operator:
1. L2 / L_inf absolute & relative error norms, RMSE, MAE, R^2.
2. Discrete PDE operator residuals (1D Heat, 1D Viscous Burgers, 2D Poisson).
3. Conservation of total mass / thermal energy across time steps.
4. Entropy & dissipative energy monotonicity (L2 energy, Boltzmann, TVD).
5. SI base-unit dimensional consistency ([M, L, T, K, mol, A, cd]).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

Array = np.ndarray
_EPS = 1e-15


@dataclass(frozen=True)
class ErrorMetrics:
    """Pointwise and integral discrepancy metrics between prediction and reference."""

    l2_abs: float
    l2_rel: float
    linf_abs: float
    linf_rel: float
    rmse: float
    mae: float
    r2: float


@dataclass(frozen=True)
class ResidualReport:
    """Discrete PDE operator residual statistics."""

    equation: str
    l2_norm: float
    linf_norm: float
    rel_l2: float
    mean_abs: float
    per_step_l2: List[float]


@dataclass(frozen=True)
class ConservationReport:
    """Mass or thermal-energy conservation audit over a trajectory."""

    quantity: str
    initial: float
    final: float
    max_abs_drift: float
    max_rel_drift: float
    tolerance_rel: float
    passed: bool
    values: List[float]


@dataclass(frozen=True)
class EntropyReport:
    """Monotonicity check for dissipative energy or thermodynamic entropy."""

    kind: str
    direction: str
    initial: float
    final: float
    max_violation: float
    tolerance: float
    is_monotone: bool
    passed: bool
    values: List[float]


@dataclass(frozen=True)
class DimensionVector:
    """Exact SI base-unit exponents: (kg, m, s, K, mol, A, cd)."""

    kg: int = 0
    m: int = 0
    s: int = 0
    K: int = 0
    mol: int = 0
    A: int = 0
    cd: int = 0

    def __mul__(self, other: "DimensionVector") -> "DimensionVector":
        return DimensionVector(
            self.kg + other.kg,
            self.m + other.m,
            self.s + other.s,
            self.K + other.K,
            self.mol + other.mol,
            self.A + other.A,
            self.cd + other.cd,
        )

    def __truediv__(self, other: "DimensionVector") -> "DimensionVector":
        return DimensionVector(
            self.kg - other.kg,
            self.m - other.m,
            self.s - other.s,
            self.K - other.K,
            self.mol - other.mol,
            self.A - other.A,
            self.cd - other.cd,
        )

    def __pow__(self, power: int) -> "DimensionVector":
        return DimensionVector(
            self.kg * power,
            self.m * power,
            self.s * power,
            self.K * power,
            self.mol * power,
            self.A * power,
            self.cd * power,
        )

    def format_si(self) -> str:
        """Render clean SI exponent notation (e.g., 'm^2 s^-1')."""
        names = ("kg", "m", "s", "K", "mol", "A", "cd")
        vals = (self.kg, self.m, self.s, self.K, self.mol, self.A, self.cd)
        parts = []
        for name, exp in zip(names, vals):
            if exp == 1:
                parts.append(name)
            elif exp != 0:
                parts.append(f"{name}^{exp}")
        return " ".join(parts) if parts else "1 (dimensionless)"


@dataclass(frozen=True)
class DimensionalReport:
    """Result of SI dimensional consistency verification for a PDE."""

    equation: str
    consistent: bool
    term_dimensions: Dict[str, str]
    mismatches: List[str]


SI_UNITS: Dict[str, DimensionVector] = {
    "dimensionless": DimensionVector(),
    "temperature": DimensionVector(K=1),
    "length": DimensionVector(m=1),
    "time": DimensionVector(s=1),
    "velocity": DimensionVector(m=1, s=-1),
    "acceleration": DimensionVector(m=1, s=-2),
    "diffusivity": DimensionVector(m=2, s=-1),
    "kinematic_viscosity": DimensionVector(m=2, s=-1),
    "dynamic_viscosity": DimensionVector(kg=1, m=-1, s=-1),
    "density": DimensionVector(kg=1, m=-3),
    "pressure": DimensionVector(kg=1, m=-1, s=-2),
    "heat_source_rate": DimensionVector(K=1, s=-1),
    "poisson_potential": DimensionVector(K=1),
    "poisson_rhs_K": DimensionVector(K=1, m=-2),
    "force_density": DimensionVector(kg=1, m=-2, s=-2),
}


def compute_error_metrics(
    u_pred: Array,
    u_ref: Array,
    dx: float = 1.0,
    dy: Optional[float] = None,
) -> ErrorMetrics:
    """Compute weighted L2, L_inf, RMSE, MAE, and R^2 error metrics."""
    pred = np.asarray(u_pred, dtype=np.float64)
    ref = np.asarray(u_ref, dtype=np.float64)
    if pred.shape != ref.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs ref {ref.shape}.")
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(ref))):
        raise ValueError("Non-finite values detected in error computation.")

    weight = dx if dy is None else dx * dy
    diff = pred - ref
    l2_abs = float(np.sqrt(np.sum(diff * diff) * weight))
    ref_l2 = float(np.sqrt(np.sum(ref * ref) * weight))
    l2_rel = float(l2_abs / max(ref_l2, _EPS))

    linf_abs = float(np.max(np.abs(diff)))
    ref_linf = float(np.max(np.abs(ref)))
    linf_rel = float(linf_abs / max(ref_linf, _EPS))

    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum((ref - np.mean(ref)) ** 2))
    r2 = 1.0 if ss_tot < _EPS else float(1.0 - ss_res / ss_tot)
    return ErrorMetrics(
        l2_abs=l2_abs,
        l2_rel=l2_rel,
        linf_abs=linf_abs,
        linf_rel=linf_rel,
        rmse=rmse,
        mae=mae,
        r2=r2,
    )


def integrate_1d(u: Array, dx: float, bc: str = "periodic") -> float:
    """Integrate a 1D field with boundary-appropriate quadrature."""
    u = np.asarray(u, dtype=np.float64)
    if dx <= 0.0:
        raise ValueError("dx must be positive.")
    if bc.lower() == "periodic":
        return float(np.sum(u) * dx)
    # Composite trapezoidal rule for bounded domains (matches ghost-cell Neumann).
    return float((0.5 * u[0] + np.sum(u[1:-1]) + 0.5 * u[-1]) * dx)


def _laplacian_1d(u: Array, dx: float, bc: str) -> Array:
    """Compute second-order discrete Laplacian d^2 u / dx^2."""
    inv_dx2 = 1.0 / (dx * dx)
    bc_key = bc.lower()
    if bc_key == "periodic":
        return (np.roll(u, 1) - 2.0 * u + np.roll(u, -1)) * inv_dx2
    if bc_key == "neumann":
        out = np.empty_like(u)
        out[0] = 2.0 * (u[1] - u[0]) * inv_dx2
        out[1:-1] = (u[:-2] - 2.0 * u[1:-1] + u[2:]) * inv_dx2
        out[-1] = 2.0 * (u[-2] - u[-1]) * inv_dx2
        return out
    if bc_key == "dirichlet":
        return (u[:-2] - 2.0 * u[1:-1] + u[2:]) * inv_dx2
    raise ValueError(f"Unsupported boundary condition: {bc!r}")


def heat_1d_residual(
    u_history: Array,
    dx: float,
    dt: float,
    alpha: float,
    bc: str = "dirichlet",
    source_history: Optional[Array] = None,
) -> ResidualReport:
    """Evaluate Crank-Nicolson discrete PDE residual for the 1D heat equation."""
    u_hist = np.asarray(u_history, dtype=np.float64)
    if u_hist.ndim != 2 or u_hist.shape[0] < 2:
        raise ValueError("u_history must be 2D with shape (n_time, nx) and n_time >= 2.")
    bc_key = bc.lower()
    per_step: List[float] = []
    all_res = []
    scale_acc = []

    for n in range(u_hist.shape[0] - 1):
        u_n = u_hist[n]
        u_np1 = u_hist[n + 1]
        lap_n = _laplacian_1d(u_n, dx, bc_key)
        lap_np1 = _laplacian_1d(u_np1, dx, bc_key)
        if bc_key == "dirichlet":
            du_dt = (u_np1[1:-1] - u_n[1:-1]) / dt
        else:
            du_dt = (u_np1 - u_n) / dt
        res = du_dt - 0.5 * alpha * (lap_n + lap_np1)
        if source_history is not None:
            s_n = source_history[n, 1:-1] if bc_key == "dirichlet" else source_history[n]
            s_np1 = source_history[n + 1, 1:-1] if bc_key == "dirichlet" else source_history[n + 1]
            res = res - 0.5 * (s_n + s_np1)
        per_step.append(float(np.sqrt(np.mean(res * res))))
        all_res.append(res)
        scale_acc.append(np.abs(du_dt) + 0.5 * alpha * (np.abs(lap_n) + np.abs(lap_np1)))

    flat = np.concatenate(all_res)
    scale = float(np.sqrt(np.mean(np.concatenate(scale_acc) ** 2)))
    l2 = float(np.sqrt(np.mean(flat * flat)))
    return ResidualReport(
        equation="heat_1d",
        l2_norm=l2,
        linf_norm=float(np.max(np.abs(flat))),
        rel_l2=float(l2 / max(scale, _EPS)),
        mean_abs=float(np.mean(np.abs(flat))),
        per_step_l2=per_step,
    )


def burgers_1d_residual(
    u_history: Array,
    dx: float,
    dt: float,
    nu: float,
    bc: str = "periodic",
) -> ResidualReport:
    """Evaluate midpoint conservative PDE residual for 1D viscous Burgers."""
    u_hist = np.asarray(u_history, dtype=np.float64)
    if u_hist.ndim != 2 or u_hist.shape[0] < 2:
        raise ValueError("u_history must be 2D with shape (n_time, nx) and n_time >= 2.")
    bc_key = bc.lower()
    if bc_key not in {"periodic", "dirichlet"}:
        raise ValueError(f"Unsupported boundary condition: {bc!r}")

    def _rhs_flux(u: Array) -> Tuple[Array, Array]:
        if bc_key == "periodic":
            flux_x = (0.5 * (np.roll(u, -1) ** 2 - np.roll(u, 1) ** 2)) / (2.0 * dx)
            diff = nu * (np.roll(u, 1) - 2.0 * u + np.roll(u, -1)) / (dx * dx)
            return flux_x, diff
        flux_x = (0.5 * (u[2:] ** 2 - u[:-2] ** 2)) / (2.0 * dx)
        diff = nu * (u[:-2] - 2.0 * u[1:-1] + u[2:]) / (dx * dx)
        return flux_x, diff

    per_step: List[float] = []
    all_res = []
    scale_acc = []
    for n in range(u_hist.shape[0] - 1):
        u_n = u_hist[n]
        u_np1 = u_hist[n + 1]
        fx_n, d_n = _rhs_flux(u_n)
        fx_np1, d_np1 = _rhs_flux(u_np1)
        du_dt = (u_np1 - u_n) / dt if bc_key == "periodic" else (u_np1[1:-1] - u_n[1:-1]) / dt
        res = du_dt + 0.5 * (fx_n + fx_np1) - 0.5 * (d_n + d_np1)
        per_step.append(float(np.sqrt(np.mean(res * res))))
        all_res.append(res)
        scale_acc.append(np.abs(du_dt) + 0.5 * (np.abs(fx_n) + np.abs(fx_np1)) + 0.5 * (np.abs(d_n) + np.abs(d_np1)))

    flat = np.concatenate(all_res)
    scale = float(np.sqrt(np.mean(np.concatenate(scale_acc) ** 2)))
    l2 = float(np.sqrt(np.mean(flat * flat)))
    return ResidualReport(
        equation="burgers_1d",
        l2_norm=l2,
        linf_norm=float(np.max(np.abs(flat))),
        rel_l2=float(l2 / max(scale, _EPS)),
        mean_abs=float(np.mean(np.abs(flat))),
        per_step_l2=per_step,
    )


def poisson_2d_residual(
    u: Array,
    rhs: Array,
    dx: float,
    dy: float,
    bc: str = "dirichlet",
) -> ResidualReport:
    """Evaluate 5-point discrete residual -(u_xx + u_yy) - rhs for 2D Poisson."""
    u = np.asarray(u, dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64)
    if u.shape != rhs.shape or u.ndim != 2:
        raise ValueError("u and rhs must be 2D arrays with identical shapes.")
    bc_key = bc.lower()
    if bc_key == "periodic":
        lap = (
            (np.roll(u, 1, axis=0) - 2.0 * u + np.roll(u, -1, axis=0)) / (dx * dx)
            + (np.roll(u, 1, axis=1) - 2.0 * u + np.roll(u, -1, axis=1)) / (dy * dy)
        )
        res = -lap - rhs
        scale = float(np.sqrt(np.mean(rhs * rhs)))
    elif bc_key == "dirichlet":
        lap = (
            (u[:-2, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[2:, 1:-1]) / (dx * dx)
            + (u[1:-1, :-2] - 2.0 * u[1:-1, 1:-1] + u[1:-1, 2:]) / (dy * dy)
        )
        f_int = rhs[1:-1, 1:-1]
        res = -lap - f_int
        scale = float(np.sqrt(np.mean(f_int * f_int)))
    else:
        raise ValueError(f"Unsupported boundary condition: {bc!r}")

    l2 = float(np.sqrt(np.mean(res * res)))
    return ResidualReport(
        equation="poisson_2d",
        l2_norm=l2,
        linf_norm=float(np.max(np.abs(res))),
        rel_l2=float(l2 / max(scale, _EPS)),
        mean_abs=float(np.mean(np.abs(res))),
        per_step_l2=[l2],
    )


def check_mass_conservation(
    u_history: Array,
    dx: float,
    bc: str = "periodic",
    tol_rel: float = 1e-6,
    quantity: str = "total_mass",
) -> ConservationReport:
    """Verify invariance of M(t) = int u(x, t) dx across a 1D trajectory."""
    u_hist = np.asarray(u_history, dtype=np.float64)
    if u_hist.ndim != 2 or u_hist.shape[0] < 2:
        raise ValueError("u_history must have shape (n_time, nx) with n_time >= 2.")
    masses = [integrate_1d(u_hist[n], dx=dx, bc=bc) for n in range(u_hist.shape[0])]
    m0 = masses[0]
    denom = max(abs(m0), max(abs(m) for m in masses), _EPS)
    # If initial mass is effectively zero (e.g. odd periodic wave), normalize by L1 field scale.
    if denom < 1e-12:
        denom = max(integrate_1d(np.abs(u_hist[0]), dx=dx, bc=bc), _EPS)
    drifts_abs = [abs(m - m0) for m in masses]
    max_abs = float(max(drifts_abs))
    max_rel = float(max_abs / denom)
    return ConservationReport(
        quantity=quantity,
        initial=float(m0),
        final=float(masses[-1]),
        max_abs_drift=max_abs,
        max_rel_drift=max_rel,
        tolerance_rel=float(tol_rel),
        passed=bool(max_rel <= tol_rel),
        values=masses,
    )


def check_thermal_energy_conservation(
    u_history: Array,
    dx: float,
    rho_cp: float = 1.0,
    bc: str = "neumann",
    tol_rel: float = 1e-6,
) -> ConservationReport:
    """Verify conservation of thermal energy E_th(t) = rho * c_p * int T(x, t) dx."""
    if rho_cp <= 0.0:
        raise ValueError("rho_cp must be strictly positive.")
    return check_mass_conservation(
        u_history=np.asarray(u_history, dtype=np.float64) * rho_cp,
        dx=dx,
        bc=bc,
        tol_rel=tol_rel,
        quantity="thermal_energy",
    )


def check_entropy_monotonicity(
    u_history: Array,
    dx: float,
    bc: str = "periodic",
    kind: str = "l2_energy",
    tol: float = 1e-9,
) -> EntropyReport:
    """Verify dissipative entropy/energy monotonicity over time.

    Supported ``kind`` values:
    - ``"l2_energy"``:  E(t) = 0.5 * int u^2 dx (non-increasing for homogeneous Heat/Burgers).
    - ``"boltzmann"``:  S(t) = -int p ln(p) dx where p = u / int u dx > 0 (non-decreasing).
    - ``"tvd"``:        Total variation TV(t) = sum |u_{i+1} - u_i| (non-increasing).
    """
    u_hist = np.asarray(u_history, dtype=np.float64)
    if u_hist.ndim != 2 or u_hist.shape[0] < 2:
        raise ValueError("u_history must have shape (n_time, nx) with n_time >= 2.")
    kind_key = kind.lower()
    vals: List[float] = []

    if kind_key == "l2_energy":
        direction = "non_increasing"
        for n in range(u_hist.shape[0]):
            vals.append(0.5 * integrate_1d(u_hist[n] ** 2, dx=dx, bc=bc))
        diffs = np.diff(np.asarray(vals))
        max_viol = float(max(0.0, np.max(diffs)))
    elif kind_key == "boltzmann":
        direction = "non_decreasing"
        for n in range(u_hist.shape[0]):
            u = u_hist[n]
            if np.any(u <= 0.0):
                raise ValueError("Boltzmann entropy requires strictly positive field values.")
            mass = integrate_1d(u, dx=dx, bc=bc)
            p = u / max(mass, _EPS)
            vals.append(-integrate_1d(p * np.log(p), dx=dx, bc=bc))
        diffs = np.diff(np.asarray(vals))
        max_viol = float(max(0.0, -np.min(diffs)))
    elif kind_key == "tvd":
        direction = "non_increasing"
        for n in range(u_hist.shape[0]):
            u = u_hist[n]
            if bc.lower() == "periodic":
                tv = float(np.sum(np.abs(np.roll(u, -1) - u)))
            else:
                tv = float(np.sum(np.abs(np.diff(u))))
            vals.append(tv)
        diffs = np.diff(np.asarray(vals))
        max_viol = float(max(0.0, np.max(diffs)))
    else:
        raise ValueError(f"Unsupported entropy kind: {kind!r}")

    scale = max(abs(vals[0]), 1.0)
    is_mono = bool(max_viol <= tol * scale)
    return EntropyReport(
        kind=kind_key,
        direction=direction,
        initial=float(vals[0]),
        final=float(vals[-1]),
        max_violation=max_viol,
        tolerance=float(tol),
        is_monotone=is_mono,
        passed=is_mono,
        values=vals,
    )


def verify_pde_dimensional_consistency(
    equation: str,
    units: Optional[Dict[str, DimensionVector]] = None,
) -> DimensionalReport:
    """Verify that every additive term in a PDE shares identical SI base dimensions."""
    eq = equation.lower()
    u_map = {} if units is None else dict(units)
    length = u_map.get("x", SI_UNITS["length"])
    time = u_map.get("t", SI_UNITS["time"])

    terms: Dict[str, DimensionVector] = {}
    if eq == "heat_1d":
        temp = u_map.get("u", SI_UNITS["temperature"])
        alpha = u_map.get("alpha", SI_UNITS["diffusivity"])
        terms["u_t"] = temp / time
        terms["alpha_u_xx"] = alpha * temp / (length ** 2)
        if "source" in u_map:
            terms["source"] = u_map["source"]
    elif eq == "burgers_1d":
        vel = u_map.get("u", SI_UNITS["velocity"])
        nu = u_map.get("nu", SI_UNITS["kinematic_viscosity"])
        terms["u_t"] = vel / time
        terms["u_u_x"] = (vel ** 2) / length
        terms["nu_u_xx"] = nu * vel / (length ** 2)
        if "source" in u_map:
            terms["source"] = u_map["source"]
    elif eq == "poisson_2d":
        phi = u_map.get("u", SI_UNITS["poisson_potential"])
        ly = u_map.get("y", length)
        rhs = u_map.get("rhs", SI_UNITS["poisson_rhs_K"])
        terms["-u_xx"] = phi / (length ** 2)
        terms["-u_yy"] = phi / (ly ** 2)
        terms["rhs"] = rhs
    elif eq == "navier_stokes_momentum":
        rho = u_map.get("rho", SI_UNITS["density"])
        vel = u_map.get("u", SI_UNITS["velocity"])
        p = u_map.get("p", SI_UNITS["pressure"])
        mu = u_map.get("mu", SI_UNITS["dynamic_viscosity"])
        terms["rho_u_t"] = rho * vel / time
        terms["rho_u_grad_u"] = rho * (vel ** 2) / length
        terms["grad_p"] = p / length
        terms["mu_lap_u"] = mu * vel / (length ** 2)
    else:
        raise ValueError(f"Unsupported PDE equation for dimensional audit: {equation!r}")

    term_items = list(terms.items())
    ref_name, ref_dim = term_items[0]
    mismatches = [
        f"{name} has [{dim.format_si()}] != {ref_name} [{ref_dim.format_si()}]"
        for name, dim in term_items[1:]
        if dim != ref_dim
    ]
    return DimensionalReport(
        equation=eq,
        consistent=(len(mismatches) == 0),
        term_dimensions={k: v.format_si() for k, v in terms.items()},
        mismatches=mismatches,
    )


def verify_surrogate_prediction(
    u0_batch: Array,
    y_pred_batch: Array,
    y_true_batch: Array,
    dx: float,
    bc: str = "periodic",
    mass_tol_rel: float = 0.05,
    rel_l2_tol: float = 0.25,
) -> Dict[str, Any]:
    """Run an independent physics audit over a batch of surrogate (u0 -> u_T) predictions."""
    def _to_2d(arr: Array) -> Array:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 3 and a.shape[1] == 1:
            return a[:, 0, :]
        return a

    u0 = _to_2d(u0_batch)
    yp = _to_2d(y_pred_batch)
    yt = _to_2d(y_true_batch)
    if u0.shape != yp.shape or yp.shape != yt.shape:
        raise ValueError("Batch shapes for u0, y_pred, and y_true must match.")

    rel_l2s: List[float] = []
    mass_drifts: List[float] = []
    energy_monotone = 0
    for i in range(u0.shape[0]):
        err = compute_error_metrics(yp[i], yt[i], dx=dx)
        rel_l2s.append(err.l2_rel)
        mass_rep = check_mass_conservation(
            np.vstack([u0[i], yp[i]]), dx=dx, bc=bc, tol_rel=mass_tol_rel
        )
        mass_drifts.append(mass_rep.max_rel_drift)
        ent_rep = check_entropy_monotonicity(
            np.vstack([u0[i], yp[i]]), dx=dx, bc=bc, kind="l2_energy", tol=1e-6
        )
        if ent_rep.is_monotone:
            energy_monotone += 1

    mean_rel_l2 = float(np.mean(rel_l2s))
    max_mass_drift = float(np.max(mass_drifts))
    mean_mass_drift = float(np.mean(mass_drifts))
    energy_rate = float(energy_monotone / u0.shape[0])
    passed = bool(mean_rel_l2 <= rel_l2_tol and max_mass_drift <= mass_tol_rel)
    return {
        "n_samples": int(u0.shape[0]),
        "mean_rel_l2": mean_rel_l2,
        "max_rel_l2": float(np.max(rel_l2s)),
        "mean_mass_drift_rel": mean_mass_drift,
        "max_mass_drift_rel": max_mass_drift,
        "energy_monotone_fraction": energy_rate,
        "rel_l2_tolerance": float(rel_l2_tol),
        "mass_tolerance_rel": float(mass_tol_rel),
        "passed": passed,
    }


def dataclass_to_dict(obj: Any) -> Dict[str, Any]:
    """Convert verification dataclasses cleanly to JSON-serializable dictionaries."""
    return asdict(obj)
