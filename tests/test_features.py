import numpy as np

from essoru.augment import self_pairs, type_swap_negatives, unrelated_negatives
from essoru.features import (
    PairFeaturizer, content_words, has_negation, numbers, strip_politeness, type_pair_tendency,
)
from essoru.tfidf import TfIdf
from essoru.text import words


def test_nezaket_temizligi():
    assert strip_politeness("Merhaba, iyi günler. Burs ne zaman yatar acaba? Teşekkürler") == "burs ne zaman yatar"
    assert strip_politeness("Hocam merhaba yurt nerede") == "yurt nerede"
    assert strip_politeness("İyi günler") == ""


def test_icerik_kelimeleri():
    assert content_words("Burs için nereye başvurmam gerekiyor acaba?") == {"burs", "başvurmam"}
    assert content_words("Yurtta internet var mı?") == {"yurtta", "internet"}


def test_sayi_ve_olumsuzluk():
    assert numbers("2. sınıf 3 kredi") == {"2", "3"}
    assert has_negation("Burs verilmiyor mu?")
    assert has_negation("Hazırlık zorunlu değil mi?")
    assert not has_negation("Mezun olunca ne olur?")


class _Emb:
    def __init__(self):
        r = np.random.default_rng(0)
        self.cache = {}
        self.r = r
        self.W_in = np.zeros((1, 8))

    def word_vector(self, w):
        if w not in self.cache:
            self.cache[w] = self.r.normal(size=8)
        return self.cache[w]


class _Enc:
    def __init__(self, emb):
        self.emb = emb

    def encode(self, m):
        vs = [self.emb.word_vector(w) for w in words(m)]
        return np.mean(vs, 0) if vs else np.zeros(8)


def _featurizer():
    sorular = ["burs ne zaman yatar", "yurt nerede", "kütüphane kaçta kapanır", "burs nereye başvurulur"]
    emb = _Emb()
    tf = TfIdf(words).fit(sorular)
    return PairFeaturizer(emb, _Enc(emb), tf, tf, {})


def test_ozellik_boyutu_ve_degismezlik():
    f = _featurizer()
    a = f.features("Burs ne zaman yatar?", "Yurt nerede?")
    assert a.shape == (len(f.names),)
    b = f.features("Merhaba, burs ne zaman yatar? Teşekkürler", "yurt nerede acaba")
    assert np.allclose(a, b)


def test_ayni_soru_ozellikleri():
    f = _featurizer()
    v = dict(zip(f.names, f.features("Burs ne zaman yatar?", "burs ne zaman yatar")))
    assert v["jaccard"] == 1.0 and v["fark_payi"] == 0.0 and v["tur_cakisma"] == 0.0


def test_tur_egilimi():
    ciftler = [("burs ne zaman", "yurt ne zaman", 1), ("burs ne zaman", "yurt nerede", 0),
               ("x ne zaman", "y nerede", 0)]
    e = type_pair_tendency(ciftler)
    assert e[("yer", "zaman")] < 0 < e[("zaman", "zaman")]


def test_artirma():
    sorular = ["Burs ne zaman verilecek?", "Yurt nerede?", "Kütüphane kaçta kapanır?", "Kayıt nasıl yapılır?",
               "Kulübe nasıl üye olunur?"]
    oz = self_pairs(sorular, n=10, seed=0)
    assert all(a == b and y == 1 for a, b, y in oz)
    tur = type_swap_negatives(sorular, n=10, seed=0)
    assert all(y == 0 and a != b for a, b, y in tur)
    assert len(tur) == 5
    ciftler = [{"q1": "Kayıt nasıl yapılır?", "q2": "Kayıt işlemi nasıl yapılıyor?", "label": 1}]
    ilg = unrelated_negatives(sorular + ["Kayıt işlemi nasıl yapılıyor?"], ciftler, n=10, seed=0)
    for a, b, y in ilg:
        assert y == 0 and not (content_words(a) & content_words(b))
        assert {a, b} != {"Kayıt nasıl yapılır?", "Kayıt işlemi nasıl yapılıyor?"}
