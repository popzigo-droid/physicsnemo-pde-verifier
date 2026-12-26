"""Deterministic CLI benchmark for solvers, physics verification, and FNO surrogates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .conservation import (
    burgers_1d_residual,
    check_entropy_monotonicity,
    check_mass_conservation,
    check_thermal_energy_conservation,
    compute_error_metrics,
    dataclass_to_dict,
    heat_1d_residual,
    poisson_2d_residual,
    verify_pde_dimensional_consistency,
    verify_surrogate_prediction,
)
from .fno_surrogate import (
    create_fno_surrogate,
    generate_burgers_1d_dataset,
    generate_heat_1d_dataset,
    get_backend_info,
)
from .plotting import render_convergence_conservation_plot
from .solvers import (
    empirical_convergence_order,
    exact_burgers_1d_cole_hopf_wave,
    exact_heat_1d_cosine_neumann,
    exact_heat_1d_sine,
    exact_poisson_2d_mms,
    exact_poisson_2d_periodic_mms,
    rhs_poisson_2d_mms,
    rhs_poisson_2d_periodic_mms,
    solve_burgers_1d_rk4,
    solve_heat_1d_crank_nicolson,
    solve_poisson_2d_fft,
    solve_poisson_2d_sor,
)


def _run_convergence_sweeps() -> Dict[str, Any]:
    # 1. 1D Heat Crank-Nicolson (refining dx and dt together => O(dx^2 + dt^2) = O(dx^2))
    alpha = 0.05
    t_final_h = 0.5
    heat_n = [17, 33, 65, 129]
    heat_dx: List[float] = []
    heat_err: List[float] = []
    for n in heat_n:
        x = np.linspace(0.0, 1.0, n)
        dx = float(x[1] - x[0])
        steps = 2 * (n - 1)
        dt = t_final_h / steps
        u0 = exact_heat_1d_sine(x, 0.0, alpha=alpha, mode=1, length=1.0)
        res = solve_heat_1d_crank_nicolson(u0, x, alpha=alpha, dt=dt, n_steps=steps, bc="dirichlet")
        u_exact = exact_heat_1d_sine(x, t_final_h, alpha=alpha, mode=1, length=1.0)
        metrics = compute_error_metrics(res.u_history[-1], u_exact, dx=dx)
        heat_dx.append(dx)
        heat_err.append(metrics.l2_rel)
    heat_order, heat_r2 = empirical_convergence_order(heat_dx, heat_err)

    # 2. 1D Viscous Burgers RK4 vs exact Cole-Hopf periodic wave
    nu = 0.12
    t_final_b = 0.4
    burg_n = [24, 48, 96, 192]
    burg_dx: List[float] = []
    burg_err: List[float] = []
    for n in burg_n:
        x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        dx = float(x[1] - x[0])
        # Small dt chosen to stay cleanly inside RK4 diffusive envelope at finest grid.
        dt_target = min(0.004, 0.25 * dx * dx / nu)
        steps = int(np.ceil(t_final_b / dt_target))
        dt = t_final_b / steps
        u0 = exact_burgers_1d_cole_hopf_wave(x, 0.0, nu=nu, c0=1.35)
        res = solve_burgers_1d_rk4(
            u0, x, nu=nu, dt=dt, n_steps=steps, bc="periodic", formulation="conservative"
        )
        u_exact = exact_burgers_1d_cole_hopf_wave(x, t_final_b, nu=nu, c0=1.35)
        metrics = compute_error_metrics(res.u_history[-1], u_exact, dx=dx)
        burg_dx.append(dx)
        burg_err.append(metrics.l2_rel)
    burg_order, burg_r2 = empirical_convergence_order(burg_dx, burg_err)

    # 3. 2D Poisson Red-Black SOR vs exact Dirichlet eigenmode
    pois_n = [17, 25, 33, 49]
    pois_dx: List[float] = []
    pois_err: List[float] = []
    pois_iters: List[int] = []
    for n in pois_n:
        x = np.linspace(0.0, 1.0, n)
        y = np.linspace(0.0, 1.0, n)
        dx = float(x[1] - x[0])
        xx, yy = np.meshgrid(x, y, indexing="ij")
        rhs = rhs_poisson_2d_mms(xx, yy, lx=1.0, ly=1.0, mx=1, my=1)
        exact = exact_poisson_2d_mms(xx, yy, lx=1.0, ly=1.0, mx=1, my=1)
        res = solve_poisson_2d_sor(rhs, dx=dx, dy=dx, tol=1e-11, max_iter=15000)
        metrics = compute_error_metrics(res.u, exact, dx=dx, dy=dx)
        pois_dx.append(dx)
        pois_err.append(metrics.l2_rel)
        pois_iters.append(res.iterations)
    pois_order, pois_r2 = empirical_convergence_order(pois_dx, pois_err)

    # Cross-check spectral FFT & DST-I solvers
    nx_fft = 64
    xp = np.linspace(0.0, 2.0 * np.pi, nx_fft, endpoint=False)
    yp = np.linspace(0.0, 2.0 * np.pi, nx_fft, endpoint=False)
    xxp, yyp = np.meshgrid(xp, yp, indexing="ij")
    rhs_p = rhs_poisson_2d_periodic_mms(xxp, yyp, mx=2, my=3)
    exact_p = exact_poisson_2d_periodic_mms(xxp, yyp, mx=2, my=3)
    fft_res = solve_poisson_2d_fft(rhs_p, lx=2.0 * np.pi, ly=2.0 * np.pi, bc="periodic", mode="spectral")
    fft_err = compute_error_metrics(fft_res.u, exact_p, dx=fft_res.dx, dy=fft_res.dy)

    nd = 33
    xd = np.linspace(0.0, 1.0, nd)
    xxd, yyd = np.meshgrid(xd, xd, indexing="ij")
    rhs_d = rhs_poisson_2d_mms(xxd, yyd, mx=2, my=1)
    dst_res = solve_poisson_2d_fft(rhs_d, lx=1.0, ly=1.0, bc="dirichlet", mode="discrete_fd")
    dst_res_chk = poisson_2d_residual(dst_res.u, rhs_d, dst_res.dx, dst_res.dy, bc="dirichlet")

    return {
        "heat_1d_cn": {
            "grid_sizes": heat_n,
            "dx": heat_dx,
            "rel_l2": heat_err,
            "order": heat_order,
            "r2": heat_r2,
        },
        "burgers_1d_rk4": {
            "grid_sizes": burg_n,
            "dx": burg_dx,
            "rel_l2": burg_err,
            "order": burg_order,
            "r2": burg_r2,
        },
        "poisson_2d_sor": {
            "grid_sizes": pois_n,
            "dx": pois_dx,
            "rel_l2": pois_err,
            "iterations": pois_iters,
            "order": pois_order,
            "r2": pois_r2,
        },
        "poisson_2d_fft_periodic": {
            "grid_size": nx_fft,
            "rel_l2": fft_err.l2_rel,
            "linf_abs": fft_err.linf_abs,
        },
        "poisson_2d_dst1_dirichlet": {
            "grid_size": nd,
            "residual_l2": dst_res_chk.l2_norm,
            "residual_rel_l2": dst_res_chk.rel_l2,
        },
    }


def _run_trajectory_audits() -> Dict[str, Any]:
    # Insulated Neumann Heat trajectory (exact trapezoidal energy/mass conservation + entropy growth)
    xh = np.linspace(0.0, 1.0, 65)
    alpha = 0.04
    dt_h = 0.01
    steps_h = 60
    u0_h = exact_heat_1d_cosine_neumann(xh, 0.0, alpha=alpha, mode=1, length=1.0, offset=1.2, amplitude=0.6)
    res_h = solve_heat_1d_crank_nicolson(u0_h, xh, alpha=alpha, dt=dt_h, n_steps=steps_h, bc="neumann")
    h_res_rep = heat_1d_residual(res_h.u_history, dx=res_h.dx, dt=dt_h, alpha=alpha, bc="neumann")
    h_mass_rep = check_thermal_energy_conservation(res_h.u_history, dx=res_h.dx, bc="neumann", tol_rel=1e-11)
    h_ent_l2 = check_entropy_monotonicity(res_h.u_history, dx=res_h.dx, bc="neumann", kind="l2_energy")
    h_ent_boltz = check_entropy_monotonicity(res_h.u_history, dx=res_h.dx, bc="neumann", kind="boltzmann")
    m0_h = h_mass_rep.values[0]
    h_drift_series = [abs(m - m0_h) / max(abs(m0_h), 1e-12) for m in h_mass_rep.values[1:]]

    # Periodic Viscous Burgers trajectory (conservative flux form + Cole-Hopf positive offset)
    xb = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    nu = 0.1
    dt_b = 0.005
    steps_b = 120
    u0_b = 0.8 + 0.5 * np.sin(xb) + 0.2 * np.cos(2.0 * xb)
    res_b = solve_burgers_1d_rk4(
        u0_b, xb, nu=nu, dt=dt_b, n_steps=steps_b, bc="periodic", formulation="conservative"
    )
    b_res_rep = burgers_1d_residual(res_b.u_history, dx=res_b.dx, dt=dt_b, nu=nu, bc="periodic")
    b_mass_rep = check_mass_conservation(res_b.u_history, dx=res_b.dx, bc="periodic", tol_rel=1e-11)
    b_ent_l2 = check_entropy_monotonicity(res_b.u_history, dx=res_b.dx, bc="periodic", kind="l2_energy")
    m0_b = b_mass_rep.values[0]
    b_drift_series = [abs(m - m0_b) / max(abs(m0_b), 1e-12) for m in b_mass_rep.values[1:]]

    return {
        "heat_neumann": {
            "t": res_h.t[1:].tolist(),
            "residual_l2": h_res_rep.per_step_l2,
            "mass_rel_drift": h_drift_series,
            "residual_summary": {
                "l2_norm": h_res_rep.l2_norm,
                "rel_l2": h_res_rep.rel_l2,
                "linf_norm": h_res_rep.linf_norm,
            },
            "max_mass_drift_rel": h_mass_rep.max_rel_drift,
            "mass_passed": h_mass_rep.passed,
            "l2_energy_monotone": h_ent_l2.is_monotone,
            "boltzmann_entropy_monotone": h_ent_boltz.is_monotone,
        },
        "burgers_periodic": {
            "t": res_b.t[1:].tolist(),
            "residual_l2": b_res_rep.per_step_l2,
            "mass_rel_drift": b_drift_series,
            "residual_summary": {
                "l2_norm": b_res_rep.l2_norm,
                "rel_l2": b_res_rep.rel_l2,
                "linf_norm": b_res_rep.linf_norm,
            },
            "max_mass_drift_rel": b_mass_rep.max_rel_drift,
            "mass_passed": b_mass_rep.passed,
            "l2_energy_monotone": b_ent_l2.is_monotone,
            "cfl_number": res_b.stability.cfl_number,
        },
    }


def run_benchmark(
    output_dir: str | Path = "results",
    backend: str = "auto",
    epochs: int = 60,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run complete deterministic benchmark and write JSON + PNG artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    convergence = _run_convergence_sweeps()
    trajectories = _run_trajectory_audits()

    dim_checks = {
        eq: dataclass_to_dict(verify_pde_dimensional_consistency(eq))
        for eq in ("heat_1d", "burgers_1d", "poisson_2d", "navier_stokes_momentum")
    }

    # Deterministic surrogate verification benchmark (runs on PhysicsNeMo CPU or pure NumPy)
    x_tr, y_tr, x_va, y_va, meta = generate_heat_1d_dataset(
        n_train=40, n_val=16, nx=64, alpha=0.08, dt=0.01, n_steps=40, seed=seed
    )
    surrogate = create_fno_surrogate(backend=backend, n_modes=12, seed=seed)
    if surrogate.backend_name == "numpy_spectral":
        surr_rep = surrogate.fit(
            x_tr, y_tr, x_va, y_va, equation="heat_1d", epochs=epochs, lr=5e-2, seed=seed, dx=meta["dx"]
        )
        preds_proj = surrogate.predict(x_va, enforce_mass_projection=True, dx=meta["dx"])
    else:
        surr_rep = surrogate.fit(
            x_tr, y_tr, x_va, y_va, equation="heat_1d", epochs=min(epochs, 45), lr=5e-3, seed=seed
        )
        preds_proj = surrogate.predict(x_va, enforce_mass_projection=True)

    physics_audit = verify_surrogate_prediction(
        u0_batch=x_va,
        y_pred_batch=preds_proj,
        y_true_batch=y_va,
        dx=meta["dx"],
        bc="periodic",
        mass_tol_rel=1e-6,
        rel_l2_tol=0.25,
    )

    # Also evaluate Burgers dataset with selected backend
    xb_tr, yb_tr, xb_va, yb_va, metab = generate_burgers_1d_dataset(
        n_train=40, n_val=16, nx=64, nu=0.08, dt=0.005, n_steps=60, seed=seed + 1
    )
    surr_b = create_fno_surrogate(backend=backend, n_modes=12, seed=seed + 1)
    if surr_b.backend_name == "numpy_spectral":
        surr_b_rep = surr_b.fit(
            xb_tr, yb_tr, xb_va, yb_va, equation="burgers_1d", epochs=epochs, lr=4e-2, seed=seed + 1, dx=metab["dx"]
        )
    else:
        surr_b_rep = surr_b.fit(
            xb_tr, yb_tr, xb_va, yb_va, equation="burgers_1d", epochs=min(epochs, 45), lr=5e-3, seed=seed + 1
        )

    summary: Dict[str, Any] = {
        "schema_version": "1.0",
        "package_version": "1.0.0",
        "seed": seed,
        "backend_info": get_backend_info(),
        "convergence": convergence,
        "trajectories": trajectories,
        "dimensional_checks": dim_checks,
        "surrogate_benchmark": surr_rep.to_dict(),
        "surrogate_burgers_benchmark": surr_b_rep.to_dict(),
        "surrogate_heat_physics_audit": physics_audit,
        "all_gates_passed": bool(
            convergence["heat_1d_cn"]["order"] > 1.85
            and convergence["burgers_1d_rk4"]["order"] > 1.85
            and convergence["poisson_2d_sor"]["order"] > 1.85
            and trajectories["heat_neumann"]["mass_passed"]
            and trajectories["burgers_periodic"]["mass_passed"]
            and trajectories["heat_neumann"]["l2_energy_monotone"]
            and trajectories["heat_neumann"]["boltzmann_entropy_monotone"]
            and trajectories["burgers_periodic"]["l2_energy_monotone"]
            and all(v["consistent"] for v in dim_checks.values())
            and surr_rep.val_loss_final < surr_rep.val_loss_initial
            and physics_audit["passed"]
        ),
    }

    json_path = out_dir / "pde_benchmark_summary.json"
    png_path = out_dir / "pde_convergence_conservation.png"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    render_convergence_conservation_plot(summary, png_path)
    return summary


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic PDE solver, conservation, and FNO surrogate benchmark."
    )
    parser.add_argument("--output-dir", default="results", help="Directory for JSON and PNG outputs.")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "physicsnemo", "numpy_spectral"),
        help="Surrogate backend to benchmark.",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs for surrogate.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    summary = run_benchmark(
        output_dir=args.output_dir,
        backend=args.backend,
        epochs=args.epochs,
        seed=args.seed,
    )
    conv = summary["convergence"]
    traj = summary["trajectories"]
    surr = summary["surrogate_benchmark"]
    surr_b = summary["surrogate_burgers_benchmark"]
    print(f"[PDE-VERIFIER] all_gates_passed={summary['all_gates_passed']}")
    print(
        f"  Heat 1D CN order={conv['heat_1d_cn']['order']:.3f} (R2={conv['heat_1d_cn']['r2']:.5f}) "
        f"| Neumann mass_drift={traj['heat_neumann']['max_mass_drift_rel']:.3e}"
    )
    print(
        f"  Burgers 1D RK4 order={conv['burgers_1d_rk4']['order']:.3f} (R2={conv['burgers_1d_rk4']['r2']:.5f}) "
        f"| mass_drift={traj['burgers_periodic']['max_mass_drift_rel']:.3e}"
    )
    print(
        f"  Poisson 2D SOR order={conv['poisson_2d_sor']['order']:.3f} "
        f"| FFT periodic rel_l2={conv['poisson_2d_fft_periodic']['rel_l2']:.3e}"
    )
    print(
        f"  Surrogate Heat ({surr['backend']}): val_loss {surr['val_loss_initial']:.5e} -> "
        f"{surr['val_loss_final']:.5e} (-{surr['val_loss_reduction_pct']:.2f}%) "
        f"| raw_mass_drift={surr['max_mass_drift_rel_raw']:.3e}"
    )
    print(
        f"  Surrogate Burgers ({surr_b['backend']}): val_loss {surr_b['val_loss_initial']:.5e} -> "
        f"{surr_b['val_loss_final']:.5e} (-{surr_b['val_loss_reduction_pct']:.2f}%) "
        f"| raw_mass_drift={surr_b['max_mass_drift_rel_raw']:.3e}"
    )
    return 0 if summary["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
