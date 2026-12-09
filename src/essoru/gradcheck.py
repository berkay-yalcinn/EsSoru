"""Sayısal türevle gradyan denetimi."""

import numpy as np


def numeric_grad(f, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Merkezi farkla f'nin x'e göre gradyanını hesaplar; x yerinde değişip geri yüklenir."""
    g = np.zeros_like(x, dtype=float)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        eski = x[i]
        x[i] = eski + eps
        a = f(x)
        x[i] = eski - eps
        b = f(x)
        x[i] = eski
        g[i] = (a - b) / (2 * eps)
    return g


def rel_error(a: np.ndarray, b: np.ndarray) -> float:
    """Göreli hata: |a-b| / max(|a|+|b|, küçük sayı)."""
    return float(np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))))
