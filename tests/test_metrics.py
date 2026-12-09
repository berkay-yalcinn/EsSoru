import itertools

import numpy as np

from essoru.metrics import (
    accuracy, bootstrap_ci, controlled_auc, prf, reliability_bins, roc_auc, spearman, wilson,
)


def _kaba_auc(y, s):
    pos = [b for a, b in zip(y, s) if a == 1]
    neg = [b for a, b in zip(y, s) if a == 0]
    top = 0.0
    for p, n in itertools.product(pos, neg):
        top += 1.0 if p > n else 0.5 if p == n else 0.0
    return top / (len(pos) * len(neg))


def test_auc_kaba_kuvvetle_ayni():
    r = np.random.default_rng(0)
    y = r.integers(0, 2, 200)
    s = np.round(r.random(200), 1)  # bilerek eşitlik içerir
    assert abs(roc_auc(y, s) - _kaba_auc(y, s)) < 1e-12


def test_auc_uc_durumlar():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 1], [0.5, 0.5]) == 0.5


def test_prf_ve_dogruluk():
    y = np.array([1, 1, 0, 0, 1])
    t = np.array([1, 0, 0, 1, 1])
    assert accuracy(y, t) == 0.6
    p, r, f = prf(y, t)
    assert abs(p - 2 / 3) < 1e-12 and abs(r - 2 / 3) < 1e-12 and abs(f - 2 / 3) < 1e-12


def test_wilson_bilinen_deger():
    lo, hi = wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    lo, hi = wilson(0, 0)
    assert lo == 0.0 and hi == 1.0


def test_bootstrap_araligi_noktayi_icerir():
    r = np.random.default_rng(1)
    y = r.integers(0, 2, 300)
    s = y * 0.5 + r.random(300)
    nokta = roc_auc(y, s)
    lo, hi = bootstrap_ci(roc_auc, y, s, n=300, seed=0)
    assert lo <= nokta <= hi
    assert hi - lo < 0.2


def test_spearman():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-12
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-12


def test_kontrollu_auc_dilim_ici():
    # Örtüşme dilimi tek başına ayırıyor, dilim içinde puan rastgele: kontrollü AUC 0,5 civarı.
    r = np.random.default_rng(2)
    ortusme = np.repeat([0.0, 0.5, 1.0], 400)
    y = (r.random(1200) < ortusme * 0.8 + 0.1).astype(int)
    s = ortusme + r.random(1200) * 0.01
    kontrollu, dilimler = controlled_auc(y, s, ortusme, sinirlar=[0.25, 0.75])
    assert roc_auc(y, s) > 0.75
    assert abs(kontrollu - 0.5) < 0.08
    assert len(dilimler) == 3


def test_guvenilirlik_dilimleri():
    p = np.array([0.05, 0.15, 0.95, 0.85])
    y = np.array([0, 0, 1, 1])
    dilim, ece = reliability_bins(y, p, n=10)
    assert sum(d["sayi"] for d in dilim) == 4
    assert ece < 0.2
