"""FNO surrogate bridge for NVIDIA PhysicsNeMo 2.3.0 with pure-NumPy spectral fallback.

Safety policy
-------------
When ``device="cpu"`` is requested (the default for verification runs), this
module strictly keeps all tensors and parameters on CPU and refuses to touch
any CUDA device. Set ``CUDA_VISIBLE_DEVICES=-1`` before importing PyTorch for
complete process-level GPU isolation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .conservation import integrate_1d
from .solvers import solve_burgers_1d_rk4, solve_heat_1d_crank_nicolson

Array = np.ndarray


def is_torch_available() -> bool:
    """Return True if PyTorch can be imported."""
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def is_physicsnemo_available() -> bool:
    """Return True if NVIDIA PhysicsNeMo FNO can be imported."""
    try:
        from physicsnemo.models.fno import FNO  # noqa: F401
        return True
    except Exception:
        return False


def get_backend_info() -> Dict[str, Any]:
    """Inspect available neural-operator backends without touching any GPU."""
    info: Dict[str, Any] = {
        "numpy_version": np.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_available": False,
        "torch_version": None,
        "torch_cuda_available": False,
        "physicsnemo_available": False,
        "physicsnemo_version": None,
        "default_backend": "numpy_spectral",
    }
    try:
        import torch

        info["torch_available"] = True
        info["torch_version"] = torch.__version__
        # Only query CUDA if not explicitly masked away; with -1 this returns False safely.
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        pass

    try:
        import physicsnemo
        from physicsnemo.models.fno import FNO  # noqa: F401

        info["physicsnemo_available"] = True
        info["physicsnemo_version"] = getattr(physicsnemo, "__version__", "unknown")
        info["default_backend"] = "physicsnemo_fno"
    except Exception:
        pass
    return info


@dataclass(frozen=True)
class SurrogateTrainingReport:
    """Structured summary produced by surrogate training and validation."""

    backend: str
    equation: str
    device: str
    parameter_count: int
    epochs: int
    train_samples: int
    val_samples: int
    nx: int
    elapsed_sec: float
    train_loss_history: List[float]
    val_loss_history: List[float]
    val_loss_initial: float
    val_loss_final: float
    val_loss_reduction_pct: float
    val_rel_l2_initial: float
    val_rel_l2_final: float
    max_mass_drift_rel_raw: float
    max_mass_drift_rel_projected: float
    cuda_visible_devices: Optional[str]
    torch_cuda_available: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sample_periodic_ic(rng: np.random.Generator, x: Array, length: float, max_mode: int, offset_range: Tuple[float, float]) -> Array:
    """Generate a smooth periodic multi-mode initial condition."""
    offset = float(rng.uniform(offset_range[0], offset_range[1]))
    u = np.full_like(x, offset, dtype=np.float64)
    for k in range(1, max_mode + 1):
        amp = float(rng.uniform(-0.45, 0.45)) / (k ** 1.15)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        u += amp * np.sin(2.0 * np.pi * k * x / length + phase)
    return u


def generate_heat_1d_dataset(
    n_train: int = 48,
    n_val: int = 16,
    nx: int = 64,
    length: float = 2.0 * np.pi,
    alpha: float = 0.08,
    dt: float = 0.01,
    n_steps: int = 40,
    seed: int = 42,
) -> Tuple[Array, Array, Array, Array, Dict[str, Any]]:
    """Generate deterministic periodic 1D Heat (u0 -> u_T) dataset."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, length, nx, endpoint=False, dtype=np.float64)
    dx = float(x[1] - x[0])
    total = n_train + n_val
    xs = np.empty((total, 1, nx), dtype=np.float32)
    ys = np.empty((total, 1, nx), dtype=np.float32)

    max_mass_drift = 0.0
    for i in range(total):
        u0 = _sample_periodic_ic(rng, x, length=length, max_mode=4, offset_range=(0.5, 1.5))
        res = solve_heat_1d_crank_nicolson(
            u0=u0, x=x, alpha=alpha, dt=dt, n_steps=n_steps, bc="periodic"
        )
        u_t = res.u_history[-1]
        m0 = integrate_1d(u0, dx, bc="periodic")
        mt = integrate_1d(u_t, dx, bc="periodic")
        max_mass_drift = max(max_mass_drift, abs(mt - m0) / max(abs(m0), 1e-12))
        xs[i, 0] = u0.astype(np.float32)
        ys[i, 0] = u_t.astype(np.float32)

    meta = {
        "equation": "heat_1d",
        "bc": "periodic",
        "nx": nx,
        "length": length,
        "dx": dx,
        "alpha": alpha,
        "dt": dt,
        "n_steps": n_steps,
        "t_final": dt * n_steps,
        "seed": seed,
        "reference_max_mass_drift_rel": float(max_mass_drift),
    }
    return xs[:n_train], ys[:n_train], xs[n_train:], ys[n_train:], meta


def generate_burgers_1d_dataset(
    n_train: int = 48,
    n_val: int = 16,
    nx: int = 64,
    length: float = 2.0 * np.pi,
    nu: float = 0.08,
    dt: float = 0.005,
    n_steps: int = 80,
    seed: int = 123,
) -> Tuple[Array, Array, Array, Array, Dict[str, Any]]:
    """Generate deterministic periodic 1D Viscous Burgers (u0 -> u_T) dataset."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, length, nx, endpoint=False, dtype=np.float64)
    dx = float(x[1] - x[0])
    total = n_train + n_val
    xs = np.empty((total, 1, nx), dtype=np.float32)
    ys = np.empty((total, 1, nx), dtype=np.float32)

    max_mass_drift = 0.0
    max_cfl = 0.0
    for i in range(total):
        u0 = _sample_periodic_ic(rng, x, length=length, max_mode=3, offset_range=(0.4, 1.2))
        res = solve_burgers_1d_rk4(
            u0=u0,
            x=x,
            nu=nu,
            dt=dt,
            n_steps=n_steps,
            bc="periodic",
            formulation="conservative",
            enforce_stability=True,
        )
        u_t = res.u_history[-1]
        m0 = integrate_1d(u0, dx, bc="periodic")
        mt = integrate_1d(u_t, dx, bc="periodic")
        max_mass_drift = max(max_mass_drift, abs(mt - m0) / max(abs(m0), 1e-12))
        max_cfl = max(max_cfl, res.stability.cfl_number)
        xs[i, 0] = u0.astype(np.float32)
        ys[i, 0] = u_t.astype(np.float32)

    meta = {
        "equation": "burgers_1d",
        "bc": "periodic",
        "nx": nx,
        "length": length,
        "dx": dx,
        "nu": nu,
        "dt": dt,
        "n_steps": n_steps,
        "t_final": dt * n_steps,
        "seed": seed,
        "reference_max_mass_drift_rel": float(max_mass_drift),
        "reference_max_cfl": float(max_cfl),
    }
    return xs[:n_train], ys[:n_train], xs[n_train:], ys[n_train:], meta


def project_mass_conservation(u0: Array, u_pred: Array) -> Array:
    """Shift periodic prediction uniformly so its spatial mean matches u0 exactly."""
    u0_arr = np.asarray(u0, dtype=np.float64)
    yp_arr = np.asarray(u_pred, dtype=np.float64)
    mean_shift = np.mean(u0_arr, axis=-1, keepdims=True) - np.mean(yp_arr, axis=-1, keepdims=True)
    return yp_arr + mean_shift


def _batch_rel_l2(y_pred: Array, y_true: Array) -> float:
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    num = np.sqrt(np.sum((yp - yt) ** 2, axis=-1))
    den = np.maximum(np.sqrt(np.sum(yt ** 2, axis=-1)), 1e-12)
    return float(np.mean(num / den))


def _batch_max_mass_drift(u0: Array, y_pred: Array) -> float:
    m0 = np.mean(np.asarray(u0, dtype=np.float64), axis=-1)
    mp = np.mean(np.asarray(y_pred, dtype=np.float64), axis=-1)
    den = np.maximum(np.abs(m0), 1e-12)
    return float(np.max(np.abs(mp - m0) / den))


class BaseFNOSurrogate:
    """Common interface for PhysicsNeMo and pure-NumPy spectral surrogates."""

    backend_name: str = "base"

    def parameter_count(self) -> int:
        raise NotImplementedError

    def predict(self, x: Array, enforce_mass_projection: bool = False) -> Array:
        raise NotImplementedError

    def fit(
        self,
        x_train: Array,
        y_train: Array,
        x_val: Array,
        y_val: Array,
        equation: str = "heat_1d",
        epochs: int = 40,
        lr: float = 3e-3,
        batch_size: int = 16,
        mass_loss_weight: float = 0.0,
        seed: int = 7,
    ) -> SurrogateTrainingReport:
        raise NotImplementedError


class NumpySpectralSurrogate(BaseFNOSurrogate):
    """Pure-NumPy 1D spectral operator surrogate (no PyTorch or PhysicsNeMo needed).

    Lifts input field ``u`` to nonlinear basis channels ``[u, u^2, u_x]`` and
    learns complex Fourier multipliers ``W_k`` on modes ``0 .. n_modes - 1`` plus
    a real residual gain via Adam optimization in frequency space.
    """

    backend_name = "numpy_spectral"

    def __init__(self, n_modes: int = 12, in_features: int = 3, seed: int = 7) -> None:
        self.n_modes = int(n_modes)
        self.in_features = int(in_features)
        rng = np.random.default_rng(seed)
        # Complex weights shape (n_modes, in_features) initialized near small random perturbation
        self.weights = (
            rng.normal(0.0, 0.02, size=(self.n_modes, self.in_features))
            + 1j * rng.normal(0.0, 0.02, size=(self.n_modes, self.in_features))
        ).astype(np.complex128)
        self.bias_zero = np.zeros(1, dtype=np.float64)

    def _lift_fft(self, x: Array, dx: float = 1.0) -> Tuple[Array, int]:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 3 and x_arr.shape[1] == 1:
            u = x_arr[:, 0, :]
        elif x_arr.ndim == 2:
            u = x_arr
        else:
            raise ValueError(f"Expected shape (N, 1, Nx) or (N, Nx), got {x_arr.shape}.")
        nx = u.shape[-1]
        u_x = (np.roll(u, -1, axis=-1) - np.roll(u, 1, axis=-1)) / (2.0 * dx)
        feats = np.stack([u, u * u, u_x], axis=1)  # (N, 3, Nx)
        f_hat = np.fft.rfft(feats, axis=-1)  # (N, 3, nx//2+1)
        m = min(self.n_modes, f_hat.shape[-1])
        return f_hat[:, :, :m], nx

    def _forward_raw(self, x: Array, dx: float = 1.0) -> Tuple[Array, Array, int]:
        f_hat, nx = self._lift_fft(x, dx=dx)
        m = f_hat.shape[-1]
        w = self.weights[:m]  # (m, 3)
        y_hat = np.zeros((f_hat.shape[0], nx // 2 + 1), dtype=np.complex128)
        # Contract input features for each Fourier mode k
        y_hat[:, :m] = np.einsum("nfk,kf->nk", f_hat, w)
        y_hat[:, 0] += self.bias_zero[0] * nx
        y = np.fft.irfft(y_hat, n=nx, axis=-1)
        return y, f_hat, nx

    def parameter_count(self) -> int:
        # Each complex weight contributes 2 real scalar parameters.
        return int(2 * self.weights.size + self.bias_zero.size)

    def predict(self, x: Array, enforce_mass_projection: bool = False, dx: float = 1.0) -> Array:
        x_arr = np.asarray(x, dtype=np.float64)
        had_channel = x_arr.ndim == 3
        y, _, _ = self._forward_raw(x_arr, dx=dx)
        if enforce_mass_projection:
            u0 = x_arr[:, 0, :] if had_channel else x_arr
            y = project_mass_conservation(u0, y)
        return y[:, None, :] if had_channel else y

    def fit(
        self,
        x_train: Array,
        y_train: Array,
        x_val: Array,
        y_val: Array,
        equation: str = "heat_1d",
        epochs: int = 80,
        lr: float = 4e-2,
        batch_size: int = 16,
        mass_loss_weight: float = 0.2,
        seed: int = 7,
        dx: float = 1.0,
    ) -> SurrogateTrainingReport:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        xt = np.asarray(x_train, dtype=np.float64)
        yt = np.asarray(y_train, dtype=np.float64)
        xv = np.asarray(x_val, dtype=np.float64)
        yv = np.asarray(y_val, dtype=np.float64)
        xt_2d = xt[:, 0, :] if xt.ndim == 3 else xt
        yt_2d = yt[:, 0, :] if yt.ndim == 3 else yt
        xv_2d = xv[:, 0, :] if xv.ndim == 3 else xv
        yv_2d = yv[:, 0, :] if yv.ndim == 3 else yv

        nx = xt_2d.shape[-1]
        n_train = xt_2d.shape[0]
        m = min(self.n_modes, nx // 2 + 1)

        # Precompute FFT tensors for exact, fast spectral backpropagation.
        f_tr, _ = self._lift_fft(xt_2d, dx=dx)
        f_va, _ = self._lift_fft(xv_2d, dx=dx)
        yt_hat = np.fft.rfft(yt_2d, axis=-1)[:, :m]
        yv_hat = np.fft.rfft(yv_2d, axis=-1)[:, :m]

        def _eval_split(y_pred_2d: Array, y_true_2d: Array) -> Tuple[float, float]:
            mse = float(np.mean((y_pred_2d - y_true_2d) ** 2))
            rel = _batch_rel_l2(y_pred_2d, y_true_2d)
            return mse, rel

        # Initial baseline before optimization
        y_va_init, _, _ = self._forward_raw(xv_2d, dx=dx)
        val_loss_init, val_rel_init = _eval_split(y_va_init, yv_2d)

        # Adam state for complex weights and scalar zero-mode bias
        m_w = np.zeros_like(self.weights[:m])
        v_w = np.zeros(self.weights[:m].shape, dtype=np.float64)
        m_b = 0.0
        v_b = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step_idx = 0

        # Mode weights for Parseval equivalence of rfft real-space MSE
        parseval = np.full(m, 2.0, dtype=np.float64)
        parseval[0] = 1.0
        if nx % 2 == 0 and m == nx // 2 + 1:
            parseval[-1] = 1.0
        parseval /= float(nx * nx)

        train_hist: List[float] = []
        val_hist: List[float] = []

        for epoch_idx in range(epochs):
            # Cosine LR decay prevents Adam overshoot on DC mode-0 bias near convergence.
            cos_scale = 0.5 * (1.0 + math.cos(math.pi * epoch_idx / max(1, epochs)))
            cur_lr = lr * (0.02 + 0.98 * cos_scale)
            perm = rng.permutation(n_train)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                fb = f_tr[idx]  # (B, 3, m)
                yb_hat = yt_hat[idx]  # (B, m)
                bs = float(idx.size)

                pred_hat = np.einsum("nfk,kf->nk", fb, self.weights[:m])
                pred_hat[:, 0] += self.bias_zero[0] * nx
                err_hat = pred_hat - yb_hat

                # d(MSE)/d(pred_hat^*) = (parseval[k] / B) * err_hat
                grad_scale = (err_hat * parseval[None, :]) / bs
                if mass_loss_weight > 0.0:
                    mean_pred = pred_hat[:, 0].real / nx
                    mean_true = yb_hat[:, 0].real / nx
                    grad_scale[:, 0] += (2.0 * mass_loss_weight / bs) * (mean_pred - mean_true) / nx

                grad_w = np.einsum("nk,nfk->kf", grad_scale, np.conj(fb)) * 2.0
                # Zero-mode imaginary part is always zero for real fields.
                grad_w[0] = grad_w[0].real + 0j
                grad_b = float(2.0 * np.sum(grad_scale[:, 0].real) * nx)

                step_idx += 1
                m_w = beta1 * m_w + (1.0 - beta1) * grad_w
                v_w = beta2 * v_w + (1.0 - beta2) * (np.abs(grad_w) ** 2)
                m_hat = m_w / (1.0 - beta1 ** step_idx)
                v_hat = v_w / (1.0 - beta2 ** step_idx)
                self.weights[:m] -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

                m_b = beta1 * m_b + (1.0 - beta1) * grad_b
                v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)
                m_b_hat = m_b / (1.0 - beta1 ** step_idx)
                v_b_hat = v_b / (1.0 - beta2 ** step_idx)
                self.bias_zero[0] -= cur_lr * m_b_hat / (math.sqrt(v_b_hat) + eps)

            y_tr_ep, _, _ = self._forward_raw(xt_2d, dx=dx)
            y_va_ep, _, _ = self._forward_raw(xv_2d, dx=dx)
            tr_mse, _ = _eval_split(y_tr_ep, yt_2d)
            va_mse, _ = _eval_split(y_va_ep, yv_2d)
            train_hist.append(tr_mse)
            val_hist.append(va_mse)

        y_va_final, _, _ = self._forward_raw(xv_2d, dx=dx)
        val_loss_final, val_rel_final = _eval_split(y_va_final, yv_2d)
        y_va_proj = project_mass_conservation(xv_2d, y_va_final)
        red_pct = 100.0 * (val_loss_init - val_loss_final) / max(val_loss_init, 1e-15)
        elapsed = time.perf_counter() - t0
        return SurrogateTrainingReport(
            backend=self.backend_name,
            equation=equation,
            device="cpu",
            parameter_count=self.parameter_count(),
            epochs=epochs,
            train_samples=n_train,
            val_samples=xv_2d.shape[0],
            nx=nx,
            elapsed_sec=round(elapsed, 4),
            train_loss_history=[round(v, 8) for v in train_hist],
            val_loss_history=[round(v, 8) for v in val_hist],
            val_loss_initial=float(val_loss_init),
            val_loss_final=float(val_loss_final),
            val_loss_reduction_pct=float(red_pct),
            val_rel_l2_initial=float(val_rel_init),
            val_rel_l2_final=float(val_rel_final),
            max_mass_drift_rel_raw=_batch_max_mass_drift(xv_2d, y_va_final),
            max_mass_drift_rel_projected=_batch_max_mass_drift(xv_2d, y_va_proj),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            torch_cuda_available=False,
        )


class PhysicsNeMoFNOSurrogate(BaseFNOSurrogate):
    """CPU-safe wrapper around ``physicsnemo.models.fno.FNO`` (v2.x)."""

    backend_name = "physicsnemo_fno"

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        dimension: int = 1,
        latent_channels: int = 16,
        num_fno_layers: int = 2,
        num_fno_modes: int = 12,
        decoder_layers: int = 1,
        decoder_layer_size: int = 16,
        padding: int = 0,
        coord_features: bool = True,
        device: str = "cpu",
        seed: int = 7,
    ) -> None:
        if device.lower() != "cpu":
            raise ValueError("CPU-safe default enforced; pass device='cpu' for isolated verification.")
        import torch
        from physicsnemo.models.fno import FNO

        self._torch = torch
        self.device = torch.device("cpu")
        torch.manual_seed(seed)
        self.model = FNO(
            in_channels=in_channels,
            out_channels=out_channels,
            decoder_layers=decoder_layers,
            decoder_layer_size=decoder_layer_size,
            dimension=dimension,
            latent_channels=latent_channels,
            num_fno_layers=num_fno_layers,
            num_fno_modes=num_fno_modes,
            padding=padding,
            coord_features=coord_features,
        ).to(self.device)

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    def predict(self, x: Array, enforce_mass_projection: bool = False) -> Array:
        torch = self._torch
        x_arr = np.asarray(x, dtype=np.float32)
        if x_arr.ndim == 2:
            x_arr = x_arr[:, None, :]
        self.model.eval()
        with torch.no_grad():
            xt = torch.from_numpy(x_arr).to(self.device)
            yt = self.model(xt).cpu().numpy().astype(np.float64)
        if enforce_mass_projection:
            yt = project_mass_conservation(x_arr.astype(np.float64), yt)
        return yt

    def fit(
        self,
        x_train: Array,
        y_train: Array,
        x_val: Array,
        y_val: Array,
        equation: str = "heat_1d",
        epochs: int = 45,
        lr: float = 5e-3,
        batch_size: int = 16,
        mass_loss_weight: float = 0.25,
        seed: int = 7,
    ) -> SurrogateTrainingReport:
        torch = self._torch
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        xt_np = np.asarray(x_train, dtype=np.float32)
        yt_np = np.asarray(y_train, dtype=np.float32)
        xv_np = np.asarray(x_val, dtype=np.float32)
        yv_np = np.asarray(y_val, dtype=np.float32)
        if xt_np.ndim == 2:
            xt_np = xt_np[:, None, :]
            yt_np = yt_np[:, None, :]
            xv_np = xv_np[:, None, :]
            yv_np = yv_np[:, None, :]

        xt = torch.from_numpy(xt_np).to(self.device)
        yt = torch.from_numpy(yt_np).to(self.device)
        xv = torch.from_numpy(xv_np).to(self.device)
        yv = torch.from_numpy(yv_np).to(self.device)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        def _eval_val() -> Tuple[float, float, Array]:
            self.model.eval()
            with torch.no_grad():
                pred = self.model(xv)
                mse = float(torch.mean((pred - yv) ** 2).item())
                pred_np = pred.cpu().numpy().astype(np.float64)
            rel = _batch_rel_l2(pred_np[:, 0, :], yv_np[:, 0, :])
            return mse, rel, pred_np

        val_loss_init, val_rel_init, _ = _eval_val()
        train_hist: List[float] = []
        val_hist: List[float] = []
        n_train = xt.shape[0]

        for _epoch in range(epochs):
            self.model.train()
            perm = rng.permutation(n_train)
            ep_losses: List[float] = []
            for start in range(0, n_train, batch_size):
                idx = torch.from_numpy(perm[start : start + batch_size]).long()
                xb = xt[idx]
                yb = yt[idx]
                optimizer.zero_grad(set_to_none=True)
                pred = self.model(xb)
                mse_loss = torch.mean((pred - yb) ** 2)
                if mass_loss_weight > 0.0:
                    mass_err = torch.mean((pred.mean(dim=-1) - xb.mean(dim=-1)) ** 2)
                    loss = mse_loss + mass_loss_weight * mass_err
                else:
                    loss = mse_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                optimizer.step()
                ep_losses.append(float(mse_loss.item()))
            scheduler.step()
            va_mse, _, _ = _eval_val()
            train_hist.append(float(np.mean(ep_losses)))
            val_hist.append(va_mse)

        val_loss_final, val_rel_final, val_pred_raw = _eval_val()
        val_pred_proj = project_mass_conservation(xv_np[:, 0, :], val_pred_raw[:, 0, :])
        red_pct = 100.0 * (val_loss_init - val_loss_final) / max(val_loss_init, 1e-15)
        elapsed = time.perf_counter() - t0
        return SurrogateTrainingReport(
            backend=self.backend_name,
            equation=equation,
            device=str(self.device),
            parameter_count=self.parameter_count(),
            epochs=epochs,
            train_samples=int(n_train),
            val_samples=int(xv.shape[0]),
            nx=int(xt.shape[-1]),
            elapsed_sec=round(elapsed, 4),
            train_loss_history=[round(v, 8) for v in train_hist],
            val_loss_history=[round(v, 8) for v in val_hist],
            val_loss_initial=float(val_loss_init),
            val_loss_final=float(val_loss_final),
            val_loss_reduction_pct=float(red_pct),
            val_rel_l2_initial=float(val_rel_init),
            val_rel_l2_final=float(val_rel_final),
            max_mass_drift_rel_raw=_batch_max_mass_drift(xv_np[:, 0, :], val_pred_raw[:, 0, :]),
            max_mass_drift_rel_projected=_batch_max_mass_drift(xv_np[:, 0, :], val_pred_proj),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            torch_cuda_available=bool(torch.cuda.is_available()),
        )


def create_fno_surrogate(
    backend: str = "auto",
    n_modes: int = 12,
    latent_channels: int = 16,
    num_fno_layers: int = 2,
    seed: int = 7,
) -> BaseFNOSurrogate:
    """Instantiate either PhysicsNeMo FNO or pure-NumPy spectral fallback."""
    key = backend.lower()
    if key == "auto":
        key = "physicsnemo" if is_physicsnemo_available() else "numpy_spectral"
    if key in {"physicsnemo", "physicsnemo_fno"}:
        return PhysicsNeMoFNOSurrogate(
            in_channels=1,
            out_channels=1,
            dimension=1,
            latent_channels=latent_channels,
            num_fno_layers=num_fno_layers,
            num_fno_modes=n_modes,
            padding=0,
            coord_features=True,
            device="cpu",
            seed=seed,
        )
    if key in {"numpy", "numpy_spectral", "fallback"}:
        return NumpySpectralSurrogate(n_modes=n_modes, seed=seed)
    raise ValueError(f"Unknown surrogate backend: {backend!r}")
