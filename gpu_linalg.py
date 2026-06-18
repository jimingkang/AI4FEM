import os
import warnings

import numpy as np


_CUPY = None
_TORCH = None
_JAX = None
_JNP = None
_JAX_DEVICE = None
_GPU_READY = False
_GPU_BACKEND = None
_GPU_DISABLED = os.environ.get("BEAM_DISABLE_GPU", "").lower() in {"1", "true", "yes", "on"}
_USE_JAX_METAL = os.environ.get("BEAM_USE_JAX_METAL", "").lower() in {"1", "true", "yes", "on"}
_JAX_ENABLE_X64 = os.environ.get("BEAM_JAX_ENABLE_X64", "").lower() in {"1", "true", "yes", "on"}
_WARNED_FALLBACK = False

if not _GPU_DISABLED:
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() > 0:
            _CUPY = cp
            _GPU_READY = True
            _GPU_BACKEND = "cupy"
    except Exception:
        _CUPY = None

    if not _GPU_READY:
        try:
            import torch

            if torch.backends.mps.is_available():
                _TORCH = torch
                _GPU_READY = True
                _GPU_BACKEND = "torch_mps"
        except Exception:
            _TORCH = None

    if not _GPU_READY and _USE_JAX_METAL:
        try:
            import jax

            jax.config.update("jax_enable_x64", _JAX_ENABLE_X64)
            import jax.numpy as jnp

            gpu_devices = [device for device in jax.devices() if device.platform.lower() != "cpu"]
            if gpu_devices:
                _JAX = jax
                _JNP = jnp
                _JAX_DEVICE = gpu_devices[0]
                _GPU_READY = True
                _GPU_BACKEND = "jax"
        except Exception:
            _JAX = None
            _JNP = None
            _JAX_DEVICE = None


def linalg_backend_name():
    if not _GPU_READY:
        return "NumPy/CPU"
    if _GPU_BACKEND == "cupy":
        return "CuPy/CUDA"
    if _GPU_BACKEND == "torch_mps":
        return "PyTorch/MPS"
    return f"JAX/{_JAX_DEVICE.platform.upper()}"


def solve_linear_system(A, b):
    """Solve A x = b on GPU when CuPy/CUDA is available, otherwise on CPU."""
    global _GPU_READY, _WARNED_FALLBACK

    if _GPU_READY and _GPU_BACKEND == "cupy":
        try:
            A_gpu = _CUPY.asarray(A)
            b_gpu = _CUPY.asarray(b)
            x_gpu = _CUPY.linalg.solve(A_gpu, b_gpu)
            _CUPY.cuda.Stream.null.synchronize()
            return _CUPY.asnumpy(x_gpu)
        except Exception as exc:
            _GPU_READY = False
            if not _WARNED_FALLBACK:
                warnings.warn(
                    f"GPU linear solve failed; falling back to NumPy/CPU ({exc})",
                    RuntimeWarning,
                    stacklevel=2,
                )
                _WARNED_FALLBACK = True

    if _GPU_READY and _GPU_BACKEND == "torch_mps":
        try:
            solve_dtype = _TORCH.float32
            A_gpu = _TORCH.as_tensor(np.asarray(A), dtype=solve_dtype, device="mps")
            b_gpu = _TORCH.as_tensor(np.asarray(b), dtype=solve_dtype, device="mps")
            x_gpu = _TORCH.linalg.solve(A_gpu, b_gpu)
            _TORCH.mps.synchronize()
            return x_gpu.detach().cpu().numpy().astype(np.asarray(b).dtype, copy=False)
        except Exception as exc:
            _GPU_READY = False
            if not _WARNED_FALLBACK:
                warnings.warn(
                    f"GPU linear solve failed; falling back to NumPy/CPU ({exc})",
                    RuntimeWarning,
                    stacklevel=2,
                )
                _WARNED_FALLBACK = True

    if _GPU_READY and _GPU_BACKEND == "jax":
        try:
            solve_dtype = _JNP.float64 if _JAX_ENABLE_X64 else _JNP.float32
            with _JAX.default_device(_JAX_DEVICE):
                A_gpu = _JNP.asarray(A, dtype=solve_dtype)
                b_gpu = _JNP.asarray(b, dtype=solve_dtype)
                x_gpu = _JNP.linalg.solve(A_gpu, b_gpu)
            return np.asarray(_JAX.device_get(x_gpu), dtype=np.asarray(b).dtype)
        except Exception as exc:
            _GPU_READY = False
            if not _WARNED_FALLBACK:
                warnings.warn(
                    f"GPU linear solve failed; falling back to NumPy/CPU ({exc})",
                    RuntimeWarning,
                    stacklevel=2,
                )
                _WARNED_FALLBACK = True

    return np.linalg.solve(A, b)


def solve_linear_system_regularized(A, b, reg=1e-8, fallback_lstsq=False):
    """Solve A x = b, retrying with diagonal regularization if needed."""
    try:
        return solve_linear_system(A, b)
    except np.linalg.LinAlgError:
        A_np = np.asarray(A)
        A_reg = A_np + reg * np.eye(A_np.shape[0], dtype=A_np.dtype)
        try:
            return solve_linear_system(A_reg, b)
        except np.linalg.LinAlgError:
            if not fallback_lstsq:
                raise
            return np.linalg.lstsq(A_reg, b, rcond=None)[0]
