"""Device detection and GPU-accelerated linear algebra.

PyTorch is optional. Without it, or without a CUDA device, every call falls
through to NumPy/SciPy; results are identical either way.
"""
import numpy as np
from scipy import linalg as _sla

try:
    import torch
    _TORCH = True
except ImportError:                                   # pragma: no cover
    torch = None
    _TORCH = False

DEVICE = 'cuda' if (_TORCH and torch.cuda.is_available()) else 'cpu'
USE_GPU = DEVICE == 'cuda'


def gpu_svd(M, full_matrices=False):
    """SVD on GPU when available, else SciPy with a NumPy fallback."""
    if USE_GPU:
        t = torch.as_tensor(np.ascontiguousarray(M), device=DEVICE, dtype=torch.float64)
        U, S, Vh = torch.linalg.svd(t, full_matrices=full_matrices)
        return U.cpu().numpy(), S.cpu().numpy(), Vh.cpu().numpy()
    try:
        return _sla.svd(M, full_matrices=full_matrices, lapack_driver='gesdd')
    except Exception:
        return np.linalg.svd(M, full_matrices=full_matrices)


def gpu_matmul(A, B):
    if USE_GPU:
        a = torch.as_tensor(np.ascontiguousarray(A), device=DEVICE, dtype=torch.float64)
        b = torch.as_tensor(np.ascontiguousarray(B), device=DEVICE, dtype=torch.float64)
        return (a @ b).cpu().numpy()
    return A @ B


def gpu_eig(M):
    """Eigendecomposition of a symmetric matrix."""
    if USE_GPU:
        t = torch.as_tensor(np.ascontiguousarray(M), device=DEVICE, dtype=torch.float64)
        w, v = torch.linalg.eigh(t)
        return w.cpu().numpy(), v.cpu().numpy()
    return np.linalg.eigh(M)


def device_report():
    return (f'device={DEVICE}  torch={"yes" if _TORCH else "no"}  '
            f'gpu={"yes" if USE_GPU else "no"}')
