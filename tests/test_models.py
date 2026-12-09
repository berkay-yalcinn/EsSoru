import numpy as np

from essoru.gradcheck import numeric_grad, rel_error
from essoru.models import MLP, Adam, LogisticRegression, Platt, Standardizer, bce_loss


def _veri(n=300, d=5, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, d))
    w = r.normal(size=d)
    y = (X @ w + 0.3 * r.normal(size=n) > 0).astype(float)
    return X, y


def test_lr_gradyan():
    X, y = _veri(20, 4)
    m = LogisticRegression(l2=0.1, seed=0)
    m.init(4)
    m.w = np.random.default_rng(1).normal(size=4)
    m.b = 0.3
    _, g = m.loss_grad(X, y)

    def f_w(w):
        m2 = LogisticRegression(l2=0.1); m2.w, m2.b = w, m.b
        return m2.loss_grad(X, y)[0]

    def f_b(b):
        m2 = LogisticRegression(l2=0.1); m2.w, m2.b = m.w, float(b[0])
        return m2.loss_grad(X, y)[0]

    assert rel_error(numeric_grad(f_w, m.w.copy()), g["w"]) < 1e-6
    assert rel_error(numeric_grad(f_b, np.array([m.b])), np.array([g["b"]])) < 1e-6


def test_mlp_gradyan():
    X, y = _veri(15, 4)
    m = MLP(hidden=6, l2=0.05, seed=2)
    m.init(4)
    _, g = m.loss_grad(X, y)
    for ad in ("W1", "b1", "W2", "b2"):
        p = getattr(m, ad)

        def f(v, ad=ad):
            eski = getattr(m, ad)
            setattr(m, ad, v)
            k = m.loss_grad(X, y)[0]
            setattr(m, ad, eski)
            return k

        n = numeric_grad(f, np.array(p, dtype=float).copy())
        assert rel_error(n, g[ad]) < 1e-5, ad


def test_adam_ikinci_derece_minimum():
    x = np.array([5.0, -3.0])
    opt = Adam(lr=0.1)
    for _ in range(2000):
        x = opt.step({"x": x}, {"x": 2 * (x - np.array([1.0, 2.0]))})["x"]
    assert np.allclose(x, [1.0, 2.0], atol=1e-3)


def test_lr_ogrenir_ve_erken_durur():
    X, y = _veri(400, 5)
    m = LogisticRegression(l2=1e-3, lr=0.05, epochs=300, patience=10, seed=0)
    gecmis = m.fit(X[:300], y[:300], X[300:], y[300:])
    acc = ((m.predict_proba(X[300:]) > 0.5) == y[300:]).mean()
    assert acc > 0.85
    assert len(gecmis) < 300


def test_mlp_dogrusal_olmayan_sinir():
    r = np.random.default_rng(0)
    X = r.uniform(-1, 1, (600, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(float)
    m = MLP(hidden=16, l2=1e-4, lr=0.02, epochs=400, patience=40, seed=0)
    m.fit(X[:500], y[:500], X[500:], y[500:])
    assert ((m.predict_proba(X[500:]) > 0.5) == y[500:]).mean() > 0.85


def test_platt_kalibrasyon():
    r = np.random.default_rng(0)
    z = r.normal(size=2000) * 3
    p_gercek = 1 / (1 + np.exp(-(0.5 * z - 1.0)))
    y = (r.random(2000) < p_gercek).astype(float)
    pl = Platt().fit(z, y)
    assert abs(pl.a - 0.5) < 0.1 and abs(pl.b + 1.0) < 0.2
    assert np.all((pl.predict(z) > 0) & (pl.predict(z) < 1))


def test_standardizer():
    X = np.array([[1.0, 10.0], [3.0, 10.0]])
    s = Standardizer().fit(X)
    Z = s.transform(X)
    assert np.allclose(Z[:, 0], [-1, 1])
    assert np.allclose(Z[:, 1], 0)


def test_bce_kararli():
    assert np.isfinite(bce_loss(np.array([1000.0, -1000.0]), np.array([1.0, 0.0])))
