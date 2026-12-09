import numpy as np

from essoru.extras import EkOzellik


class Taban:
    names = ["a"]
    vektor = False
    tur_egilim = {}

    def features(self, q1, q2):
        return np.array([float(len(q1))])


def test_ek_ozellik_sutun_ekler():
    f = EkOzellik(Taban(), [("uzunluk_b", lambda a, b: len(b)), ("ayni", lambda a, b: a == b)])
    assert f.names == ["a", "uzunluk_b", "ayni"]
    X = f.matrix([("ab", "abc"), ("x", "x")])
    assert X.shape == (2, 3)
    assert np.allclose(X, [[2, 3, 0], [1, 1, 1]])
    assert f.matrix([]).shape == (0, 3)
