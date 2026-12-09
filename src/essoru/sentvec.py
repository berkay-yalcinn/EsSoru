"""Soru vektörü: kelime vektörlerinin ortalaması, ağırlıklı ortalaması ve ortak yön çıkarma."""

import numpy as np

from essoru.text import words

MODLAR = ("ortalama", "tfidf", "sif", "ortalama_pc", "tfidf_pc", "sif_pc")


class SentenceEncoder:
    """Bir embedding modelinden soru vektörü üretir."""

    def __init__(self, emb, mod: str = "ortalama", tfidf=None, sif_a: float = 1e-3, n_pc: int = 1):
        assert mod in MODLAR, mod
        self.emb = emb
        self.mod = mod
        self.tfidf = tfidf
        self.sif_a = sif_a
        self.n_pc = n_pc
        self.pc = None
        self._d = emb.W_in.shape[1] if getattr(emb, "W_in", None) is not None else None
        if mod.startswith("sif"):
            toplam = float(emb.counts.sum())
            self._p = {w: emb.counts[i] / toplam for w, i in emb.w2i.items()}

    def _agirlik(self, w: str) -> float:
        taban = self.mod.split("_")[0]
        if taban == "tfidf":
            return self.tfidf.idf_of(w)
        if taban == "sif":
            return self.sif_a / (self.sif_a + self._p.get(w, 0.0))
        return 1.0

    def _ham(self, metin: str) -> np.ndarray | None:
        vs, ws = [], []
        for w in words(metin):
            v = self.emb.word_vector(w)
            if v is not None:
                vs.append(np.asarray(v, dtype=np.float64))
                self._d = len(v)
                ws.append(self._agirlik(w))
        if not vs:
            return None
        ws = np.asarray(ws)
        return (ws[:, None] * np.stack(vs)).sum(0) / ws.sum()

    def fit(self, train_sorulari) -> "SentenceEncoder":
        """Ortak yönü yalnızca train sorularından hesaplar."""
        if self.mod.endswith("_pc"):
            X = np.stack([v for v in (self._ham(q) for q in train_sorulari) if v is not None])
            _, _, Vt = np.linalg.svd(X, full_matrices=False)
            self.pc = Vt[: self.n_pc]
        return self

    def encode(self, metin: str) -> np.ndarray:
        v = self._ham(metin)
        if v is None:
            return np.zeros(self._d or 1)
        if self.pc is not None:
            v = v - (v @ self.pc.T) @ self.pc
        return v

    def cosine(self, m1: str, m2: str) -> float:
        a, b = self.encode(m1), self.encode(m2)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0
