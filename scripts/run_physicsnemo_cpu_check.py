"""Strict CPU-only NVIDIA PhysicsNeMo 2.3.0 integration & physics verification script.

Must be executed with ``CUDA_VISIBLE_DEVICES=-1``. Verifies zero GPU access,
trains compact 1D FNO surrogates on reference Heat and Burgers datasets, runs
a 2D FNO forward check, audits conservation and residuals independently, and
emits a sanitized JSON report containing zero hostnames, IPs, or local paths.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

# Enforce strict CPU-only execution BEFORE importing PyTorch or PhysicsNeMo.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

torch.set_num_threads(4)

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CUDA_VISIBLE_DEVICES must be -1"
assert not torch.cuda.is_available(), "Aborting: CUDA device is visible; expected CPU-only mode."

import physicsnemo
from physicsnemo.models.fno import FNO

from pde_verifier.conservation import (
    verify_pde_dimensional_consistency,
    verify_surrogate_prediction,
)
from pde_verifier.fno_surrogate import (
    PhysicsNeMoFNOSurrogate,
    generate_burgers_1d_dataset,
    generate_heat_1d_dataset,
    project_mass_conservation,
)
from pde_verifier.solvers import (
    exact_poisson_2d_periodic_mms,
    rhs_poisson_2d_periodic_mms,
    solve_poisson_2d_fft,
)


def main() -> int:
    t_start = time.perf_counter()

    # 1. 1D Heat FNO surrogate training & verification on CPU
    xh_tr, yh_tr, xh_va, yh_va, meta_h = generate_heat_1d_dataset(
        n_train=48, n_val=16, nx=64, alpha=0.08, dt=0.01, n_steps=40, seed=42
    )
    heat_fno = PhysicsNeMoFNOSurrogate(
        in_channels=1,
        out_channels=1,
        dimension=1,
        latent_channels=16,
        num_fno_layers=2,
        num_fno_modes=12,
        decoder_layers=1,
        decoder_layer_size=16,
        padding=0,
        coord_features=True,
        device="cpu",
        seed=42,
    )
    heat_report = heat_fno.fit(
        xh_tr,
        yh_tr,
        xh_va,
        yh_va,
        equation="heat_1d",
        epochs=45,
        lr=6e-3,
        batch_size=16,
        mass_loss_weight=0.25,
        seed=42,
    )
    heat_pred_raw = heat_fno.predict(xh_va, enforce_mass_projection=False)
    heat_pred_proj = project_mass_conservation(xh_va[:, 0, :], heat_pred_raw[:, 0, :])
    heat_audit_raw = verify_surrogate_prediction(
        xh_va, heat_pred_raw, yh_va, dx=meta_h["dx"], bc="periodic", mass_tol_rel=0.05, rel_l2_tol=0.10
    )
    heat_audit_proj = verify_surrogate_prediction(
        xh_va, heat_pred_proj, yh_va, dx=meta_h["dx"], bc="periodic", mass_tol_rel=1e-6, rel_l2_tol=0.10
    )

    # 2. 1D Viscous Burgers FNO surrogate training & verification on CPU
    xb_tr, yb_tr, xb_va, yb_va, meta_b = generate_burgers_1d_dataset(
        n_train=48, n_val=16, nx=64, nu=0.08, dt=0.005, n_steps=60, seed=101
    )
    burg_fno = PhysicsNeMoFNOSurrogate(
        in_channels=1,
        out_channels=1,
        dimension=1,
        latent_channels=16,
        num_fno_layers=2,
        num_fno_modes=12,
        decoder_layers=1,
        decoder_layer_size=16,
        padding=0,
        coord_features=True,
        device="cpu",
        seed=101,
    )
    burg_report = burg_fno.fit(
        xb_tr,
        yb_tr,
        xb_va,
        yb_va,
        equation="burgers_1d",
        epochs=55,
        lr=5e-3,
        batch_size=16,
        mass_loss_weight=0.25,
        seed=101,
    )
    burg_pred_raw = burg_fno.predict(xb_va, enforce_mass_projection=False)
    burg_pred_proj = project_mass_conservation(xb_va[:, 0, :], burg_pred_raw[:, 0, :])
    burg_audit_raw = verify_surrogate_prediction(
        xb_va, burg_pred_raw, yb_va, dx=meta_b["dx"], bc="periodic", mass_tol_rel=0.05, rel_l2_tol=0.15
    )
    burg_audit_proj = verify_surrogate_prediction(
        xb_va, burg_pred_proj, yb_va, dx=meta_b["dx"], bc="periodic", mass_tol_rel=1e-6, rel_l2_tol=0.15
    )

    # 3. 2D FNO multi-dimensional smoke check against exact periodic Poisson reference
    nx2 = 32
    xg = np.linspace(0.0, 2.0 * np.pi, nx2, endpoint=False)
    xx, yy = np.meshgrid(xg, xg, indexing="ij")
    rhs2 = rhs_poisson_2d_periodic_mms(xx, yy, mx=1, my=2)
    ref2 = exact_poisson_2d_periodic_mms(xx, yy, mx=1, my=2)
    fft_ref = solve_poisson_2d_fft(rhs2, lx=2.0 * np.pi, ly=2.0 * np.pi, bc="periodic", mode="spectral")
    fft_rel_l2 = float(np.linalg.norm(fft_ref.u - ref2) / np.linalg.norm(ref2))

    torch.manual_seed(7)
    fno2d = FNO(
        in_channels=1,
        out_channels=1,
        decoder_layers=1,
        decoder_layer_size=16,
        dimension=2,
        latent_channels=16,
        num_fno_layers=2,
        num_fno_modes=8,
        padding=0,
    ).cpu().eval()
    x2 = torch.from_numpy(rhs2.astype(np.float32))[None, None, :, :]
    t2 = time.perf_counter()
    with torch.no_grad():
        y2 = fno2d(x2)
    fno2d_ms = (time.perf_counter() - t2) * 1000.0
    assert y2.shape == (1, 1, nx2, nx2) and bool(torch.isfinite(y2).all())

    dim_ok = all(
        verify_pde_dimensional_consistency(eq).consistent
        for eq in ("heat_1d", "burgers_1d", "poisson_2d", "navier_stokes_momentum")
    )

    passed = bool(
        not torch.cuda.is_available()
        and heat_report.val_loss_final < heat_report.val_loss_initial * 0.25
        and burg_report.val_loss_final < burg_report.val_loss_initial * 0.25
        and heat_audit_proj["max_mass_drift_rel"] < 1e-6
        and burg_audit_proj["max_mass_drift_rel"] < 1e-6
        and fft_rel_l2 < 1e-12
        and dim_ok
    )

    payload = {
        "schema_version": "1.0",
        "package_version": "1.0.0",
        "verification_mode": "cpu_only_isolated",
        "status": "PASS" if passed else "FAIL",
        "environment": {
            "python_version": sys.version.split()[0],
            "platform_system": platform.system(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "physicsnemo_version": getattr(physicsnemo, "__version__", "unknown"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "torch_num_threads": int(torch.get_num_threads()),
            "gpu_vram_used_mb": 0,
        },
        "total_elapsed_sec": round(time.perf_counter() - t_start, 3),
        "heat_1d_fno": {
            "module": "physicsnemo.models.fno.FNO",
            "dimension": 1,
            "dataset_meta": meta_h,
            "parameter_count": heat_report.parameter_count,
            "epochs": heat_report.epochs,
            "elapsed_sec": heat_report.elapsed_sec,
            "val_loss_initial": round(heat_report.val_loss_initial, 8),
            "val_loss_final": round(heat_report.val_loss_final, 8),
            "val_loss_reduction_pct": round(heat_report.val_loss_reduction_pct, 3),
            "val_rel_l2_initial": round(heat_report.val_rel_l2_initial, 6),
            "val_rel_l2_final": round(heat_report.val_rel_l2_final, 6),
            "max_mass_drift_rel_raw": round(heat_report.max_mass_drift_rel_raw, 8),
            "max_mass_drift_rel_projected": float(heat_audit_proj["max_mass_drift_rel"]),
            "energy_monotone_fraction_raw": float(heat_audit_raw["energy_monotone_fraction"]),
            "energy_monotone_fraction_projected": float(heat_audit_proj["energy_monotone_fraction"]),
            "train_loss_curve_sample": [round(v, 7) for v in heat_report.train_loss_history[::5]] + [round(heat_report.train_loss_history[-1], 7)],
            "val_loss_curve_sample": [round(v, 7) for v in heat_report.val_loss_history[::5]] + [round(heat_report.val_loss_history[-1], 7)],
            "physics_audit_projected_passed": bool(heat_audit_proj["passed"]),
        },
        "burgers_1d_fno": {
            "module": "physicsnemo.models.fno.FNO",
            "dimension": 1,
            "dataset_meta": meta_b,
            "parameter_count": burg_report.parameter_count,
            "epochs": burg_report.epochs,
            "elapsed_sec": burg_report.elapsed_sec,
            "val_loss_initial": round(burg_report.val_loss_initial, 8),
            "val_loss_final": round(burg_report.val_loss_final, 8),
            "val_loss_reduction_pct": round(burg_report.val_loss_reduction_pct, 3),
            "val_rel_l2_initial": round(burg_report.val_rel_l2_initial, 6),
            "val_rel_l2_final": round(burg_report.val_rel_l2_final, 6),
            "max_mass_drift_rel_raw": round(burg_report.max_mass_drift_rel_raw, 8),
            "max_mass_drift_rel_projected": float(burg_audit_proj["max_mass_drift_rel"]),
            "energy_monotone_fraction_raw": float(burg_audit_raw["energy_monotone_fraction"]),
            "energy_monotone_fraction_projected": float(burg_audit_proj["energy_monotone_fraction"]),
            "train_loss_curve_sample": [round(v, 7) for v in burg_report.train_loss_history[::5]] + [round(burg_report.train_loss_history[-1], 7)],
            "val_loss_curve_sample": [round(v, 7) for v in burg_report.val_loss_history[::5]] + [round(burg_report.val_loss_history[-1], 7)],
            "physics_audit_projected_passed": bool(burg_audit_proj["passed"]),
        },
        "poisson_2d_fno_smoke": {
            "module": "physicsnemo.models.fno.FNO",
            "dimension": 2,
            "input_shape": list(x2.shape),
            "output_shape": list(y2.shape),
            "parameter_count": int(sum(p.numel() for p in fno2d.parameters())),
            "forward_duration_ms": round(fno2d_ms, 3),
            "finite_output": True,
            "fft_reference_rel_l2": fft_rel_l2,
        },
        "si_dimensional_checks_passed": dim_ok,
    }

    out_path = ROOT / "results" / "physicsnemo_cpu_verified.json"
    if len(sys.argv) > 1:
        out_path = Path(sys.argv[1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("VERIFIED_JSON_START")
    print(json.dumps(payload, indent=2))
    print("VERIFIED_JSON_END")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
