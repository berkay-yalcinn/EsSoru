import numpy as np

from essoru.evaluation import (
    PERTURBATIONS, best_threshold, consistency_excess, diag_accuracy, hard_masks, invariance,
    threshold_metrics,
)


def test_esik_dogrulugu_enbuyukler():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8, 0.9])
    t = best_threshold(y, p)
    m = threshold_metrics(y, p, t)
    assert m["acc"] == 0.8
    assert 0.1 < t <= 0.35 or 0.4 < t <= 0.8


def test_zor_maskeler():
    ciftler = [{"n1": "burs ne zaman verilecek", "n2": "burs kimlere verilecek", "label": 0},
               {"n1": "burs nerede", "n2": "yurt ücreti", "label": 0},
               {"n1": "okul harcı ne kadar", "n2": "öğrenim ücreti kaç lira", "label": 1}]
    m = hard_masks(ciftler)
    assert list(m["zor_farkli"]) == [True, False, False]
    assert list(m["zor_ayni"]) == [False, False, True]


class _Uzunluk:
    """Oyuncak puanlayıcı: uzunluk farkına bakar, nezaket temizliği yapmaz."""

    def score(self, ciftler):
        return np.array([1.0 / (1 + abs(len(a) - len(b))) for a, b in ciftler])


def test_degismezlik_bozulmayi_yakalar():
    ciftler = [{"q1": "Burs ne zaman?", "q2": "Burs ne zaman verilir?", "label": 1}]
    oran, ayrinti = invariance(_Uzunluk(), ciftler, esik=0.1)
    assert len(ayrinti) == len(PERTURBATIONS)
    assert 0.0 <= oran <= 1.0


def test_tutarlilik_asimi():
    class S:
        def score(self, ciftler):
            return np.array([0.9 if a == b else (0.95 if "x" in a else 0.5) for a, b in ciftler])
    ciftler = [{"q1": "x a", "q2": "b", "label": 1}, {"q1": "c", "q2": "d", "label": 1},
               {"q1": "e", "q2": "f", "label": 0}]
    assert consistency_excess(S(), ciftler) == 0.5


def test_tani_seti_tur_bazinda():
    satir = [{"q1": "a", "q2": "a", "label": "1", "tur": "t1"}, {"q1": "a", "q2": "b", "label": "0", "tur": "t1"},
             {"q1": "c", "q2": "d", "label": "1", "tur": "t2"}]

    class S:
        def score(self, ciftler):
            return np.array([1.0 if a == b else 0.0 for a, b in ciftler])
    sonuc = diag_accuracy(S(), satir, esik=0.5)
    assert sonuc["t1"]["acc"] == 1.0 and sonuc["t2"]["acc"] == 0.0
    assert sonuc["t1"]["n"] == 2
