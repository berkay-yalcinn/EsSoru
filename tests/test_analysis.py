import numpy as np

from essoru.analysis import load_word_sim, pca_2d, word_sim_spearman
from essoru.paths import DIAG


class _Sahte:
    def __init__(self, tablo):
        self.t = tablo

    def word_vector(self, w):
        return self.t.get(w)


def test_pca_iki_boyut_ve_varyans_sirasi():
    r = np.random.default_rng(0)
    X = r.normal(size=(200, 5)) * np.array([5.0, 2.0, 1.0, 0.5, 0.1])
    Y, oran = pca_2d(X)
    assert Y.shape == (200, 2)
    assert oran[0] > oran[1] > 0
    assert abs(Y[:, 0].mean()) < 1e-9


def test_spearman_kapsam():
    e = _Sahte({"a": np.array([1.0, 0.0]), "b": np.array([1.0, 0.1]), "c": np.array([0.0, 1.0])})
    ciftler = [("a", "b", 9.0), ("a", "c", 1.0), ("b", "c", 2.0), ("a", "yok", 5.0)]
    rho, n = word_sim_spearman(e, ciftler)
    assert n == 3
    assert rho > 0.9


def test_benzerlik_seti_okunur():
    ciftler = load_word_sim(DIAG / "kelime_benzerlik.tsv")
    assert len(ciftler) >= 50
    assert all(0 <= p <= 10 for _, _, p, _ in ciftler)
