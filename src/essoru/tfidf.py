"""Seyrek TF-IDF: kelime ya da BPE parçası düzeyinde."""

import math
from collections import Counter


class TfIdf:
    """Alt doğrusal tf, düzleştirilmiş idf ve L2 normlu seyrek vektörler."""

    def __init__(self, analyzer):
        self.analyzer = analyzer
        self.idf: dict[str, float] = {}
        self.n = 0

    def fit(self, belgeler) -> "TfIdf":
        df = Counter()
        self.n = 0
        for b in belgeler:
            df.update(set(self.analyzer(b)))
            self.n += 1
        self.idf = {t: math.log((1 + self.n) / (1 + d)) + 1.0 for t, d in df.items()}
        self._max_idf = math.log(1 + self.n) + 1.0
        return self

    def idf_of(self, t: str) -> float:
        """Görülmemiş parça en yüksek idf'i alır."""
        return self.idf.get(t, self._max_idf)

    def transform(self, metin: str) -> dict[str, float]:
        tf = Counter(self.analyzer(metin))
        v = {t: (1.0 + math.log(n)) * self.idf_of(t) for t, n in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values()))
        return {t: x / norm for t, x in v.items()} if norm > 0 else {}

    @staticmethod
    def dot(a: dict, b: dict) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(x * b.get(t, 0.0) for t, x in a.items())

    def cosine(self, m1: str, m2: str) -> float:
        return self.dot(self.transform(m1), self.transform(m2))
