import numpy as np

from essoru.alignment import DecomposableAttention
from essoru.gradcheck import numeric_grad, rel_error


def _ornek(seed=0):
    r = np.random.default_rng(seed)
    m = DecomposableAttention(d=5, h=4, seed=seed)
    # Tanh'ı denetlenebilir yapmak için ağırlıklar biraz büyütülür.
    for k in m.p:
        m.p[k] = m.p[k] + r.normal(0, 0.3, m.p[k].shape)
    return m, r.normal(size=(3, 5)), r.normal(size=(4, 5))


def test_gradyan_denetimi_her_parametre():
    m, A, B = _ornek()
    for y in (0.0, 1.0):
        _, g = m.loss_grad(A, B, y)
        for k in m.p:
            def f(x, k=k):
                eski = m.p[k]
                m.p[k] = x
                kayip = m.loss_grad(A, B, y)[0]
                m.p[k] = eski
                return kayip
            ng = numeric_grad(f, m.p[k].copy())
            assert rel_error(ng, g[k]) < 1e-5, k


def test_simetrik_ve_olasilik():
    m, A, B = _ornek(1)
    assert abs(m.logit(A, B) - m.logit(B, A)) < 1e-10
    assert 0.0 < m.predict_proba([(A, B)])[0] < 1.0


def test_ogrenebiliyor():
    r = np.random.default_rng(0)
    X = [(r.normal(size=(3, 5)), None) for _ in range(40)]
    veri = []
    for A, _ in X:
        veri.append((A, A + r.normal(0, 0.05, A.shape), 1.0))
        veri.append((A, r.normal(size=(3, 5)), 0.0))
    m = DecomposableAttention(d=5, h=8, lr=0.01, epochs=60, seed=0)
    m.fit(veri, veri)
    p = m.predict_proba([(a, b) for a, b, _ in veri])
    y = np.array([t for _, _, t in veri])
    assert ((p > 0.5) == y).mean() > 0.9
