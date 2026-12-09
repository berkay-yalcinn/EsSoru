"""Ek çift özellikleri: temel özellik çıkarıcıya eklenen sütunlar ve öncelik sırasıyla kayıtları."""

import numpy as np

from essoru.features import content_words, strip_politeness
from essoru.stemmer import stem


class EkOzellik:
    """Temel özellik çıkarıcının sütunlarına ek çift özellikleri ekler."""

    def __init__(self, taban, ekler: list[tuple[str, object]]):
        self.taban, self.ekler = taban, ekler
        self.names = list(taban.names) + [ad for ad, _ in ekler]
        self.vektor, self.tur_egilim = taban.vektor, taban.tur_egilim
        self._satir: dict = {}

    def features(self, q1: str, q2: str) -> np.ndarray:
        if (q1, q2) not in self._satir:
            ek = [float(fn(q1, q2)) for _, fn in self.ekler]
            self._satir[(q1, q2)] = np.concatenate([self.taban.features(q1, q2), ek])
        return self._satir[(q1, q2)]

    def matrix(self, ciftler) -> np.ndarray:
        if not ciftler:
            return np.zeros((0, len(self.names)))
        return np.stack([self.features(a, b) for a, b in ciftler])


# ---------- kök bulucu (#8) ----------

def kok_ozellikleri(k) -> list[tuple[str, object]]:
    """İçerik kelimelerinin kökleri üzerinden Jaccard ve tek tarafta kalan kök payı."""
    sozluk = set(k.emb.w2i)
    onbellek: dict[str, set[str]] = {}

    def kokler(q):
        if q not in onbellek:
            onbellek[q] = {stem(w, sozluk) for w in content_words(strip_politeness(q))}
        return onbellek[q]

    def jaccard(a, b):
        x, y = kokler(a), kokler(b)
        return len(x & y) / len(x | y) if x | y else 1.0

    def fark(a, b):
        x, y = kokler(a), kokler(b)
        return len(x ^ y) / len(x | y) if x | y else 0.0

    return [("kok_jaccard", jaccard), ("kok_fark_payi", fark)]


def kok_bilgi(k) -> list[str]:
    """Kök bulucunun morfem setinde ilk morfemi bulma doğruluğu (tür başına)."""
    from collections import Counter

    from essoru.morph import load_morph_set
    from essoru.paths import DIAG
    from essoru.report import fmt, md_table

    sozluk = set(k.emb.w2i)
    yontem = {"kök bulucu (embedding sözlüğüyle)": lambda w: stem(w, sozluk),
              "kök bulucu (sözlüksüz)": stem,
              "BPE ilk parça": lambda w: k.bpe.encode_word(w)[0].replace("</w>", "")}
    set_ = load_morph_set(DIAG / "morfem.tsv")
    turler = sorted({t for _, _, t in set_})
    satir = []
    for ad, fn in yontem.items():
        dogru, n = Counter(), Counter()
        for w, parca, t in set_:
            n[t] += 1
            dogru[t] += fn(w) == parca[0]
        satir.append([ad, fmt(sum(dogru.values()) / len(set_))] + [fmt(dogru[t] / n[t]) for t in turler])
    return ["### Kök bulucu: morfem setinde ilk morfem doğruluğu", "",
            md_table(["Yöntem", "Hepsi"] + turler, satir), "",
            "Set ses değişimini yüzey biçimiyle yazar (rengi → reng); kök bulucu sözlük biçimini verir (renk), "
            "bu yüzden o türde 0 alır. Yapım ekleri bilerek soyulmaz. Ek listesi ve aday seçme kuralı bu setteki "
            "hatalara bakılarak düzeltildi; bu nedenle buradaki doğruluk iyimserdir.", ""]


# Öncelik sırasıyla ekler; her biri Kaynaklar alıp (ad, fonksiyon) listesi döndürür.
EKLER = {"kök bulucu": kok_ozellikleri}
EK_BILGI = {"kök bulucu": kok_bilgi}
