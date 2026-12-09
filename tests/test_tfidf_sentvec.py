import math

import numpy as np

from essoru.sentvec import SentenceEncoder
from essoru.tfidf import TfIdf
from essoru.text import words


def test_idf_formulu():
    t = TfIdf(words).fit(["burs ne zaman", "burs nerede", "yurt nerede"])
    assert abs(t.idf["burs"] - (math.log(4 / 3) + 1)) < 1e-12
    assert abs(t.idf["zaman"] - (math.log(4 / 2) + 1)) < 1e-12


def test_kosinus_uc_durumlar():
    t = TfIdf(words).fit(["burs ne zaman", "yurt nerede", "kütüphane kaçta açılır"])
    assert abs(t.cosine("Burs ne zaman?", "burs ne zaman") - 1.0) < 1e-12
    assert t.cosine("burs ne zaman", "yurt nerede") == 0.0
    assert t.cosine("", "yurt") == 0.0


def test_gorulmemis_kelime_en_yuksek_idf():
    t = TfIdf(words).fit(["burs ne zaman", "yurt nerede"])
    v = t.transform("burs xyz")
    assert v["xyz"] > v["burs"]


class _Sahte:
    def __init__(self):
        self.t = {"burs": np.array([1.0, 0.0, 0.0]), "ne": np.array([0.0, 1.0, 0.0]),
                  "zaman": np.array([0.0, 0.0, 1.0]), "yurt": np.array([1.0, 1.0, 0.0])}

    def word_vector(self, w):
        return self.t.get(w)


def test_ortalama_ve_bos():
    e = SentenceEncoder(_Sahte(), mod="ortalama")
    assert np.allclose(e.encode("burs ne"), [0.5, 0.5, 0.0])
    assert np.allclose(e.encode("qqq"), 0.0)


def test_tfidf_agirlikli():
    t = TfIdf(words).fit(["burs ne", "yurt ne", "zaman ne"])
    e = SentenceEncoder(_Sahte(), mod="tfidf", tfidf=t)
    w_burs, w_ne = t.idf["burs"], t.idf["ne"]
    beklenen = (w_burs * np.array([1, 0, 0]) + w_ne * np.array([0, 1, 0])) / (w_burs + w_ne)
    assert np.allclose(e.encode("burs ne"), beklenen)


def test_ortak_yon_cikarilir():
    t = TfIdf(words).fit(["burs ne", "yurt ne", "zaman ne"])
    e = SentenceEncoder(_Sahte(), mod="tfidf_pc", tfidf=t).fit(["burs ne", "yurt ne", "zaman ne", "burs yurt"])
    u = e.pc[0]
    for q in ["burs ne", "yurt zaman"]:
        assert abs(e.encode(q) @ u) < 1e-9
