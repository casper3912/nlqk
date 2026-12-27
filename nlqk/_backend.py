# coding: utf-8

"""
Choose NumPy or CuPy, once, for the whole library.

CuPy (GPU) is used if both it and cupyx load. Otherwise, and always on GitHub Actions,
NumPy and SciPy (CPU) are used.
"""


import os

_USE_GPU = False
if os.getenv("GITHUB_ACTIONS") != "true":
    try:  # prefer RAPIDS libraries and GPU over numpy and CPU
        import cupy as np
        from cupyx.scipy.linalg import expm
        _USE_GPU = True
    except ImportError:  # not installed, or installed without a working CUDA
        pass
if not _USE_GPU:
    import numpy as np
    from scipy.linalg import expm

__all__ = ["np", "expm"]
