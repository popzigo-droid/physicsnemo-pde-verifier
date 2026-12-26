"""Rigorous pytest verification suite for physicsnemo-pde-verifier."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pde_verifier import (
    DimensionVector,
    NumpySpectralSurrogate,
    SI_UNITS,
    burgers_1d_residual,
    check_burgers_stability,
    check_entropy_monotonicity,
    check_heat_stability,
    check_mass_conservation,
    check_thermal_energy_conservation,
    compute_error_metrics,
    create_fno_surrogate,
    exact_burgers_1d_cole_hopf_wave,
    exact_burgers_1d_mms,
    exact_heat_1d_cosine_neumann,
    exact_heat_1d_mms,
    exact_heat_1d_sine,
    exact_poisson_2d_mms,
    exact_poisson_2d_periodic_mms,
    generate_burgers_1d_dataset,
    generate_heat_1d_dataset,
    get_backend_info,
    heat_1d_residual,
    integrate_1d,
    poisson_2d_residual,
    rhs_poisson_2d_mms,
    rhs_poisson_2d_periodic_mms,
    solve_burgers_1d_rk4,
    solve_cyclic_tridiagonal,
    solve_heat_1d_crank_nicolson,
    solve_poisson_2d_fft,
    solve_poisson_2d_sor,
    solve_tridiagonal,
    source_burgers_1d_mms,
    source_heat_1d_mms,
    verify_pde_dimensional_consistency,
    verify_surrogate_prediction,
)
from pde_verifier.benchmark_cli import run_benchmark
from pde_verifier.fno_surrogate import project_mass_conservation
from pde_verifier.solvers import empirical_convergence_order


# ---------------------------------------------------------------------------
# Linear algebra helpers & stability checks
# ---------------------------------------------------------------------------


def test_01_thomas_tridiagonal_matches_dense_solve():
    rng = np.random.default_rng(0)
    n = 20
    lower = rng.normal(0.0, 0.2, size=n - 1)
    upper = rng.normal(0.0, 0.2, size=n - 1)
    diag = np.full(n, 4.0) + rng.uniform(0.0, 0.5, size=n)
    rhs = rng.normal(size=n)
    A = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)
    x_thomas = solve_tridiagonal(lower, diag, upper, rhs)
    x_dense = np.linalg.solve(A, rhs)
    np.testing.assert_allclose(x_thomas, x_dense, rtol=1e-12, atol=1e-12)


def test_02_cyclic_tridiagonal_matches_dense_solve():
    rng = np.random.default_rng(1)
    n = 16
    rhs = rng.normal(size=n)
    lo, di, up = -0.35, 1.7, -0.35
    A = np.diag(np.full(n, di)) + np.diag(np.full(n - 1, lo), -1) + np.diag(np.full(n - 1, up), 1)
    A[0, -1] = lo
    A[-1, 0] = up
    x_cyc = solve_cyclic_tridiagonal(lo, di, up, rhs)
    x_dense = np.linalg.solve(A, rhs)
    np.testing.assert_allclose(x_cyc, x_dense, rtol=1e-12, atol=1e-12)


def test_03_heat_stability_cn_vs_ftcs():
    cn_rep = check_heat_stability(dx=0.05, dt=0.05, alpha=0.5, scheme="crank_nicolson")
    assert cn_rep.is_stable is True
    assert cn_rep.diffusion_number == pytest.approx(10.0)

    ftcs_ok = check_heat_stability(dx=0.1, dt=0.004, alpha=1.0, scheme="ftcs")
    assert ftcs_ok.is_stable is True
    ftcs_bad = check_heat_stability(dx=0.1, dt=0.01, alpha=1.0, scheme="ftcs")
    assert ftcs_bad.is_stable is False


def test_04_burgers_stability_reports_cfl_and_peclet():
    ok = check_burgers_stability(dx=0.1, dt=0.005, nu=0.1, max_abs_u=1.0)
    assert ok.is_stable is True
    assert ok.cfl_number == pytest.approx(0.05)
    assert ok.grid_peclet == pytest.approx(1.0)

    bad = check_burgers_stability(dx=0.05, dt=0.05, nu=0.2, max_abs_u=3.0)
    assert bad.is_stable is False
    assert bad.cfl_number == pytest.approx(3.0)
    assert "UNSTABLE" in bad.advisory


def test_05_burgers_enforce_stability_raises_on_bad_step():
    x = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    u0 = 4.0 * np.sin(x)
    with pytest.raises(ValueError, match="stability gate"):
        solve_burgers_1d_rk4(u0, x, nu=0.2, dt=0.5, n_steps=2, enforce_stability=True)


# ---------------------------------------------------------------------------
# 1D Heat Crank-Nicolson solver verification
# ---------------------------------------------------------------------------


def test_06_heat_dirichlet_sine_exact_and_second_order_convergence():
    alpha = 0.05
    t_final = 0.4
    dxs, errs = [], []
    for n in (17, 33, 65, 129):
        x = np.linspace(0.0, 1.0, n)
        dx = float(x[1] - x[0])
        steps = 2 * (n - 1)
        dt = t_final / steps
        u0 = exact_heat_1d_sine(x, 0.0, alpha=alpha, mode=1, length=1.0)
        res = solve_heat_1d_crank_nicolson(u0, x, alpha=alpha, dt=dt, n_steps=steps, bc="dirichlet")
        u_ex = exact_heat_1d_sine(x, t_final, alpha=alpha, mode=1, length=1.0)
        m = compute_error_metrics(res.u_history[-1], u_ex, dx=dx)
        dxs.append(dx)
        errs.append(m.l2_rel)
    order, r2 = empirical_convergence_order(dxs, errs)
    assert 1.95 <= order <= 2.08
    assert r2 > 0.9999
    assert errs[-1] < 1e-4


def test_07_heat_time_dependent_dirichlet_mms_exact():
    alpha = 0.08
    x = np.linspace(0.0, 1.0, 65)
    t_final = 0.25
    steps = 100
    dt = t_final / steps
    # Shift by linear ramp in time so endpoints are non-zero & time-dependent!
    def exact_shifted(xx: np.ndarray, tt: float) -> np.ndarray:
        return exact_heat_1d_mms(xx, tt, length=1.0, omega=2.0) + (0.3 + 0.4 * tt)

    def src_shifted(xx: np.ndarray, tt: float) -> np.ndarray:
        return source_heat_1d_mms(xx, tt, alpha=alpha, length=1.0, omega=2.0) + 0.4

    u0 = exact_shifted(x, 0.0)
    res = solve_heat_1d_crank_nicolson(
        u0,
        x,
        alpha=alpha,
        dt=dt,
        n_steps=steps,
        bc="dirichlet",
        source_fn=src_shifted,
        left_bc_fn=lambda tt: float(0.3 + 0.4 * tt),
        right_bc_fn=lambda tt: float(0.3 + 0.4 * tt),
    )
    m = compute_error_metrics(res.u_history[-1], exact_shifted(x, t_final), dx=res.dx)
    assert m.l2_rel < 2e-4
    assert m.linf_abs < 3e-4


def test_08_heat_neumann_mass_conservation_machine_precision():
    x = np.linspace(0.0, 1.0, 65)
    alpha = 0.04
    u0 = exact_heat_1d_cosine_neumann(x, 0.0, alpha=alpha, mode=2, length=1.0, offset=1.5, amplitude=0.7)
    res = solve_heat_1d_crank_nicolson(u0, x, alpha=alpha, dt=0.01, n_steps=80, bc="neumann")
    u_ex = exact_heat_1d_cosine_neumann(x, 0.8, alpha=alpha, mode=2, length=1.0, offset=1.5, amplitude=0.7)
    err = compute_error_metrics(res.u_history[-1], u_ex, dx=res.dx)
    assert err.l2_rel < 5e-4

    mass_rep = check_thermal_energy_conservation(res.u_history, dx=res.dx, rho_cp=2.5, bc="neumann", tol_rel=1e-12)
    assert mass_rep.passed is True
    assert mass_rep.max_rel_drift < 1e-12


def test_09_heat_periodic_conservation_and_residual():
    x = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    alpha = 0.1
    u0 = 1.2 + 0.6 * np.sin(x) + 0.3 * np.cos(3.0 * x)
    res = solve_heat_1d_crank_nicolson(u0, x, alpha=alpha, dt=0.01, n_steps=50, bc="periodic")
    mass_rep = check_mass_conservation(res.u_history, dx=res.dx, bc="periodic", tol_rel=1e-12)
    assert mass_rep.passed is True
    assert mass_rep.max_rel_drift < 1e-12

    res_rep = heat_1d_residual(res.u_history, dx=res.dx, dt=res.dt, alpha=alpha, bc="periodic")
    assert res_rep.l2_norm < 1e-12
    assert res_rep.linf_norm < 1e-11


def test_10_heat_entropy_and_energy_monotonicity():
    x = np.linspace(0.0, 1.0, 65)
    u0 = 1.5 + 0.8 * np.cos(np.pi * x)
    res = solve_heat_1d_crank_nicolson(u0, x, alpha=0.05, dt=0.01, n_steps=50, bc="neumann")
    e_rep = check_entropy_monotonicity(res.u_history, dx=res.dx, bc="neumann", kind="l2_energy")
    b_rep = check_entropy_monotonicity(res.u_history, dx=res.dx, bc="neumann", kind="boltzmann")
    tv_rep = check_entropy_monotonicity(res.u_history, dx=res.dx, bc="neumann", kind="tvd")
    assert e_rep.is_monotone and e_rep.final < e_rep.initial
    assert b_rep.is_monotone and b_rep.final > b_rep.initial
    assert tv_rep.is_monotone and tv_rep.final < tv_rep.initial


# ---------------------------------------------------------------------------
# 1D Viscous Burgers RK4 verification
# ---------------------------------------------------------------------------


def test_11_burgers_cole_hopf_second_order_convergence():
    nu = 0.12
    t_final = 0.4
    dxs, errs = [], []
    for n in (24, 48, 96, 192):
        x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        dx = float(x[1] - x[0])
        dt_t = min(0.004, 0.25 * dx * dx / nu)
        steps = int(math.ceil(t_final / dt_t))
        dt = t_final / steps
        u0 = exact_burgers_1d_cole_hopf_wave(x, 0.0, nu=nu, c0=1.35)
        res = solve_burgers_1d_rk4(u0, x, nu=nu, dt=dt, n_steps=steps, bc="periodic", formulation="conservative")
        u_ex = exact_burgers_1d_cole_hopf_wave(x, t_final, nu=nu, c0=1.35)
        dxs.append(dx)
        errs.append(compute_error_metrics(res.u_history[-1], u_ex, dx=dx).l2_rel)
    order, r2 = empirical_convergence_order(dxs, errs)
    assert 1.95 <= order <= 2.08
    assert r2 > 0.9999
    assert errs[-1] < 2e-4


def test_12_burgers_conservative_vs_advective_mass_drift():
    x = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    u0 = 0.8 + 0.6 * np.sin(x) + 0.3 * np.cos(2.0 * x)
    res_cons = solve_burgers_1d_rk4(u0, x, nu=0.08, dt=0.005, n_steps=120, bc="periodic", formulation="conservative")
    mass_cons = check_mass_conservation(res_cons.u_history, dx=res_cons.dx, bc="periodic", tol_rel=1e-12)
    assert mass_cons.passed is True
    assert mass_cons.max_rel_drift < 1e-12

    # Central periodic advective term u*(u_{i+1}-u_{i-1})/(2dx) also telescopes to zero up to rounding.
    res_adv = solve_burgers_1d_rk4(u0, x, nu=0.08, dt=0.005, n_steps=120, bc="periodic", formulation="advective")
    mass_adv = check_mass_conservation(res_adv.u_history, dx=res_adv.dx, bc="periodic", tol_rel=1e-12)
    assert mass_adv.passed is True
    assert mass_adv.max_rel_drift < 1e-12
    # On smooth periodic data both formulations agree closely.
    np.testing.assert_allclose(res_cons.u_history[-1], res_adv.u_history[-1], rtol=5e-3, atol=5e-3)


def test_13_burgers_mms_with_forcing():
    nu = 0.1
    x = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    t_final = 0.3
    dt = 0.003
    steps = 100
    u0 = exact_burgers_1d_mms(x, 0.0)
    res = solve_burgers_1d_rk4(
        u0,
        x,
        nu=nu,
        dt=dt,
        n_steps=steps,
        bc="periodic",
        source_fn=lambda xx, tt: source_burgers_1d_mms(xx, tt, nu=nu),
    )
    err = compute_error_metrics(res.u_history[-1], exact_burgers_1d_mms(x, t_final), dx=res.dx)
    assert err.l2_rel < 2e-3


def test_14_burgers_dirichlet_cole_hopf_boundary_conditions():
    nu = 0.15
    x = np.linspace(0.0, 1.5, 49)
    t_final = 0.2
    steps = 100
    dt = t_final / steps
    u0 = exact_burgers_1d_cole_hopf_wave(x, 0.0, nu=nu, c0=1.5)
    res = solve_burgers_1d_rk4(
        u0,
        x,
        nu=nu,
        dt=dt,
        n_steps=steps,
        bc="dirichlet",
        left_bc_fn=lambda tt: float(exact_burgers_1d_cole_hopf_wave(np.array([x[0]]), tt, nu=nu, c0=1.5)[0]),
        right_bc_fn=lambda tt: float(exact_burgers_1d_cole_hopf_wave(np.array([x[-1]]), tt, nu=nu, c0=1.5)[0]),
    )
    u_ex = exact_burgers_1d_cole_hopf_wave(x, t_final, nu=nu, c0=1.5)
    err = compute_error_metrics(res.u_history[-1], u_ex, dx=res.dx)
    assert err.l2_rel < 5e-4


def test_15_burgers_energy_dissipation_and_residual():
    x = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    u0 = 0.6 + 0.5 * np.sin(x)
    res = solve_burgers_1d_rk4(u0, x, nu=0.1, dt=0.005, n_steps=100, bc="periodic")
    ent = check_entropy_monotonicity(res.u_history, dx=res.dx, bc="periodic", kind="l2_energy")
    assert ent.is_monotone is True
    assert ent.final < ent.initial
    rrep = burgers_1d_residual(res.u_history, dx=res.dx, dt=res.dt, nu=0.1, bc="periodic")
    assert rrep.rel_l2 < 1e-4


# ---------------------------------------------------------------------------
# 2D Poisson SOR / Gauss-Seidel / FFT / DST-I verification
# ---------------------------------------------------------------------------


def test_16_poisson_sor_vs_gauss_seidel_speedup_and_accuracy():
    n = 33
    x = np.linspace(0.0, 1.0, n)
    dx = float(x[1] - x[0])
    xx, yy = np.meshgrid(x, x, indexing="ij")
    rhs = rhs_poisson_2d_mms(xx, yy, lx=1.0, ly=1.0, mx=1, my=2)
    u_ex = exact_poisson_2d_mms(xx, yy, lx=1.0, ly=1.0, mx=1, my=2)

    gs = solve_poisson_2d_sor(rhs, dx=dx, dy=dx, omega=1.0, tol=1e-9, max_iter=5000)
    sor = solve_poisson_2d_sor(rhs, dx=dx, dy=dx, omega=None, tol=1e-9, max_iter=5000)
    assert gs.converged and sor.converged
    assert sor.method == "sor_red_black"
    assert gs.method == "gauss_seidel_red_black"
    assert sor.iterations * 3 < gs.iterations  # Optimal SOR converges far faster than GS.
    assert compute_error_metrics(sor.u, u_ex, dx=dx, dy=dx).l2_rel < 5e-3


def test_17_poisson_sor_second_order_convergence():
    dxs, errs = [], []
    for n in (17, 25, 33, 49):
        x = np.linspace(0.0, 1.0, n)
        dx = float(x[1] - x[0])
        xx, yy = np.meshgrid(x, x, indexing="ij")
        rhs = rhs_poisson_2d_mms(xx, yy, mx=1, my=1)
        u_ex = exact_poisson_2d_mms(xx, yy, mx=1, my=1)
        res = solve_poisson_2d_sor(rhs, dx=dx, dy=dx, tol=1e-11, max_iter=15000)
        assert res.converged is True
        dxs.append(dx)
        errs.append(compute_error_metrics(res.u, u_ex, dx=dx, dy=dx).l2_rel)
    order, r2 = empirical_convergence_order(dxs, errs)
    assert 1.95 <= order <= 2.08
    assert r2 > 0.9999


def test_18_poisson_fft_periodic_spectral_machine_precision():
    n = 48
    lx, ly = 2.0 * np.pi, 3.0 * np.pi
    x = np.linspace(0.0, lx, n, endpoint=False)
    y = np.linspace(0.0, ly, n, endpoint=False)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    rhs = rhs_poisson_2d_periodic_mms(xx, yy, lx=lx, ly=ly, mx=2, my=3)
    u_ex = exact_poisson_2d_periodic_mms(xx, yy, lx=lx, ly=ly, mx=2, my=3)
    res = solve_poisson_2d_fft(rhs, lx=lx, ly=ly, bc="periodic", mode="spectral")
    err = compute_error_metrics(res.u, u_ex, dx=res.dx, dy=res.dy)
    assert err.l2_rel < 1e-13
    assert err.linf_abs < 1e-13


def test_19_poisson_dst1_matches_sor_to_solver_tolerance():
    n = 33
    x = np.linspace(0.0, 1.0, n)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    rhs = rhs_poisson_2d_mms(xx, yy, mx=2, my=2) + 3.0 * np.sin(np.pi * xx) * np.sin(3.0 * np.pi * yy)
    dst = solve_poisson_2d_fft(rhs, lx=1.0, ly=1.0, bc="dirichlet", mode="discrete_fd")
    sor = solve_poisson_2d_sor(rhs, dx=dst.dx, dy=dst.dy, tol=1e-11, max_iter=15000)
    np.testing.assert_allclose(dst.u, sor.u, rtol=1e-9, atol=1e-9)
    rrep = poisson_2d_residual(dst.u, rhs, dst.dx, dst.dy, bc="dirichlet")
    assert rrep.rel_l2 < 1e-12


# ---------------------------------------------------------------------------
# SI Dimensional analysis & independent verification guards
# ---------------------------------------------------------------------------


def test_20_si_dimensional_consistency_all_equations_pass():
    for eq in ("heat_1d", "burgers_1d", "poisson_2d", "navier_stokes_momentum"):
        rep = verify_pde_dimensional_consistency(eq)
        assert rep.consistent is True, f"{eq}: {rep.mismatches}"
        assert len(rep.mismatches) == 0


def test_21_si_dimensional_checker_catches_invalid_units():
    bad_heat = verify_pde_dimensional_consistency(
        "heat_1d",
        units={"u": SI_UNITS["temperature"], "alpha": SI_UNITS["velocity"]},  # wrong! missing length
    )
    assert bad_heat.consistent is False
    assert len(bad_heat.mismatches) == 1

    bad_ns = verify_pde_dimensional_consistency(
        "navier_stokes_momentum",
        units={"p": SI_UNITS["temperature"]},  # wrong!
    )
    assert bad_ns.consistent is False
    assert any("grad_p" in msg for msg in bad_ns.mismatches)


def test_22_entropy_checker_rejects_non_positive_boltzmann():
    u_hist = np.array([[1.0, 0.0, -0.5, 1.0], [0.5, 0.2, -0.1, 0.5]])
    with pytest.raises(ValueError, match="strictly positive"):
        check_entropy_monotonicity(u_hist, dx=0.1, bc="periodic", kind="boltzmann")


def test_23_error_metrics_handles_zero_reference_and_rejects_nan():
    zeros = np.zeros(8)
    m = compute_error_metrics(zeros, zeros, dx=0.1)
    assert m.l2_abs == 0.0
    assert m.l2_rel == 0.0
    assert m.r2 == 1.0

    with pytest.raises(ValueError, match="Non-finite"):
        compute_error_metrics(np.array([1.0, np.nan]), np.array([1.0, 2.0]))


def test_24_mass_conservation_detects_violation_when_drifting():
    u_hist = np.vstack([np.ones(32), np.ones(32) * 1.15])
    rep = check_mass_conservation(u_hist, dx=0.1, bc="periodic", tol_rel=1e-3)
    assert rep.passed is False
    assert rep.max_rel_drift == pytest.approx(0.15 / 1.15, rel=1e-6)


# ---------------------------------------------------------------------------
# Surrogate bridge, datasets, mass projection, and end-to-end CLI
# ---------------------------------------------------------------------------


def test_25_datasets_deterministic_and_physically_conserved():
    xh1, yh1, xv1, yv1, mh = generate_heat_1d_dataset(n_train=10, n_val=4, nx=32, seed=99)
    xh2, yh2, _, _, _ = generate_heat_1d_dataset(n_train=10, n_val=4, nx=32, seed=99)
    np.testing.assert_array_equal(xh1, xh2)
    np.testing.assert_array_equal(yh1, yh2)
    assert mh["reference_max_mass_drift_rel"] < 1e-6

    xb, yb, _, _, mb = generate_burgers_1d_dataset(n_train=8, n_val=4, nx=32, seed=77)
    assert xb.shape == (8, 1, 32) and yb.shape == (8, 1, 32)
    assert mb["reference_max_mass_drift_rel"] < 1e-6


def test_26_numpy_spectral_surrogate_learns_heat_and_projects_mass():
    xt, yt, xv, yv, meta = generate_heat_1d_dataset(
        n_train=32, n_val=12, nx=48, alpha=0.08, dt=0.01, n_steps=35, seed=11
    )
    surr = NumpySpectralSurrogate(n_modes=10, seed=11)
    rep = surr.fit(xt, yt, xv, yv, equation="heat_1d", epochs=50, lr=0.06, dx=meta["dx"], seed=11)
    assert rep.val_loss_final < rep.val_loss_initial * 0.05
    assert rep.val_rel_l2_final < 0.05
    assert rep.parameter_count == surr.parameter_count()

    preds = surr.predict(xv, enforce_mass_projection=True, dx=meta["dx"])
    audit = verify_surrogate_prediction(xv, preds, yv, dx=meta["dx"], bc="periodic", mass_tol_rel=1e-10, rel_l2_tol=0.05)
    assert audit["passed"] is True
    assert audit["max_mass_drift_rel"] < 1e-10


def test_27_numpy_spectral_surrogate_reduces_burgers_loss():
    xt, yt, xv, yv, meta = generate_burgers_1d_dataset(
        n_train=36, n_val=12, nx=48, nu=0.08, dt=0.005, n_steps=50, seed=17
    )
    surr = create_fno_surrogate(backend="numpy_spectral", n_modes=12, seed=17)
    assert isinstance(surr, NumpySpectralSurrogate)
    rep = surr.fit(xt, yt, xv, yv, equation="burgers_1d", epochs=60, lr=0.04, dx=meta["dx"], seed=17)
    assert rep.val_loss_final < rep.val_loss_initial * 0.15
    shifted = project_mass_conservation(xv[:, 0, :], surr.predict(xv, dx=meta["dx"])[:, 0, :])
    np.testing.assert_allclose(shifted.mean(axis=-1), xv[:, 0, :].mean(axis=-1), atol=1e-7)


def test_28_backend_info_and_benchmark_cli_end_to_end(tmp_path: Path):
    info = get_backend_info()
    assert "numpy_version" in info
    assert info["default_backend"] in {"numpy_spectral", "physicsnemo_fno"}

    summary = run_benchmark(output_dir=tmp_path, backend="numpy_spectral", epochs=35, seed=42)
    assert summary["all_gates_passed"] is True
    json_file = tmp_path / "pde_benchmark_summary.json"
    png_file = tmp_path / "pde_convergence_conservation.png"
    assert json_file.exists() and png_file.exists()
    assert png_file.stat().st_size > 20_000
    loaded = json.loads(json_file.read_text(encoding="utf-8"))
    assert loaded["convergence"]["heat_1d_cn"]["order"] > 1.9
    assert loaded["convergence"]["burgers_1d_rk4"]["order"] > 1.9
    assert loaded["convergence"]["poisson_2d_sor"]["order"] > 1.9


def test_29_dimension_vector_algebra_and_formatting():
    force = DimensionVector(kg=1) * SI_UNITS["acceleration"]
    assert force.format_si() == "kg m s^-2"
    pressure = force / (SI_UNITS["length"] ** 2)
    assert pressure == SI_UNITS["pressure"]
    ratio = pressure / SI_UNITS["pressure"]
    assert ratio.format_si() == "1 (dimensionless)"


def test_30_integrate_1d_periodic_vs_trapezoid():
    x_per = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    dx_per = float(x_per[1] - x_per[0])
    assert integrate_1d(np.cos(x_per) + 1.0, dx_per, bc="periodic") == pytest.approx(2.0 * np.pi, rel=1e-12)
    x_bnd = np.linspace(0.0, 1.0, 101)
    dx_bnd = float(x_bnd[1] - x_bnd[0])
    assert integrate_1d(3.0 * x_bnd ** 2, dx_bnd, bc="neumann") == pytest.approx(1.0, rel=1e-3)


def test_31_verify_surrogate_accepts_mixed_2d_and_3d_batch_shapes():
    u0 = np.ones((4, 1, 16))
    yp = np.ones((4, 16))
    yt = np.ones((4, 1, 16))
    audit = verify_surrogate_prediction(u0, yp, yt, dx=0.1, bc="periodic", mass_tol_rel=1e-12, rel_l2_tol=1e-12)
    assert audit["passed"] is True
    assert audit["max_mass_drift_rel"] == 0.0
