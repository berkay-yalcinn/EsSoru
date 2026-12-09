import numpy as np

from essoru.models import LogisticRegression, Platt, Standardizer
from essoru.predictor import Puanlayici


class SahteOzellik:
    """Kendisiyle eşleşmeyi cezalandıran tutarsız bir özellik üretir."""

    names = ["ayni", "uzunluk"]
    vektor = False
    tur_egilim = {}

    def matrix(self, ciftler):
        return np.array([[float(a == b), len(a) + len(b)] for a, b in ciftler])


def _puanlayici(tavan):
    lr = LogisticRegression()
    lr.w, lr.b = np.array([-2.0, 0.3]), 0.0
    std = Standardizer()
    std.mu, std.sd = np.zeros(2), np.ones(2)
    return Puanlayici(SahteOzellik(), std, [lr], [Platt()], tavan=tavan)


def test_tavan_tutarliligi_saglar():
    ciftler = [("ab", "abcd"), ("x", "yy"), ("abc", "abc")]
    ham = _puanlayici(False).score(ciftler)
    pu = _puanlayici(True)
    p = pu.score(ciftler)
    for (a, b), pi in zip(ciftler, p):
        assert pi <= min(pu.score([(a, a)])[0], pu.score([(b, b)])[0]) + 1e-12
    assert np.all(p <= ham + 1e-12)
    assert ham[0] > p[0]
    assert np.allclose(pu.raw_score(ciftler), ham)
