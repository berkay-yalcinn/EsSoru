"""Embedding analizi: kelime benzerliği Spearman'ı ve PCA."""

import csv
from pathlib import Path

import numpy as np

from essoru.metrics import spearman


def load_word_sim(yol: Path) -> list[tuple[str, str, float, str]]:
    """Elle hazırlanmış kelime çifti benzerlik setini okur."""
    with open(yol, encoding="utf-8") as f:
        return [(s["k1"], s["k2"], float(s["puan"]), s["tur"]) for s in csv.DictReader(f, delimiter="\t")]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def word_sim_spearman(emb, ciftler) -> tuple[float, int]:
    """Vektörü olan çiftlerde kosinüs ile insan puanı arasındaki Spearman korelasyonu ve kapsanan çift sayısı."""
    tahmin, altin = [], []
    for c in ciftler:
        a, b, puan = c[0], c[1], c[2]
        va, vb = emb.word_vector(a), emb.word_vector(b)
        if va is None or vb is None:
            continue
        tahmin.append(cosine(np.asarray(va, float), np.asarray(vb, float)))
        altin.append(puan)
    return (spearman(tahmin, altin) if len(altin) > 2 else float("nan")), len(altin)


def pca_2d(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merkezlenmiş veriyi ilk iki temel bileşene izdüşürür; açıklanan varyans oranlarını da döndürür."""
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    oran = s ** 2 / (s ** 2).sum()
    return Xc @ Vt[:2].T, oran[:2]
