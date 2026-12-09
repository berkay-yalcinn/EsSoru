"""NumPy ile çift sınıflandırıcılar: lojistik regresyon ve küçük MLP, elle gradyan, Adam, erken durma, Platt."""

import numpy as np


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=float)))


def bce_loss(z, y, w=None) -> float:
    """Logit z üzerinden kararlı ikili çapraz entropi (ağırlıklı ortalama)."""
    l = np.logaddexp(0.0, z) - y * z
    if w is None:
        return float(l.mean())
    return float((w * l).sum() / w.sum())


class Standardizer:
    """Özellikleri train ortalaması ve standart sapmasıyla ölçekler."""

    def fit(self, X):
        self.mu = X.mean(0)
        sd = X.std(0)
        self.sd = np.where(sd < 1e-8, 1.0, sd)
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


class Adam:
    """Adam eniyileyici; parametre ve gradyanları sözlükle alır."""

    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self, p: dict, g: dict) -> dict:
        self.t += 1
        out = {}
        for k in p:
            self.m[k] = self.b1 * self.m.get(k, 0.0) + (1 - self.b1) * g[k]
            self.v[k] = self.b2 * self.v.get(k, 0.0) + (1 - self.b2) * g[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            out[k] = p[k] - self.lr * mh / (np.sqrt(vh) + self.eps)
        return out


class _Taban:
    PARAM: tuple = ()

    def __init__(self, l2=1e-3, lr=0.01, epochs=200, batch=64, patience=15, seed=42):
        self.l2, self.lr, self.epochs, self.batch, self.patience, self.seed = l2, lr, epochs, batch, patience, seed

    def _al(self):
        return {k: np.array(getattr(self, k), dtype=float, copy=True) for k in self.PARAM}

    def _koy(self, p):
        for k, v in p.items():
            setattr(self, k, v)

    def fit(self, X, y, X_es, y_es, sw=None) -> list[float]:
        """Mini-batch Adam; erken durma kümesindeki kayıp patience dönem iyileşmezse durur, en iyi ağırlık geri yüklenir."""
        r = np.random.default_rng(self.seed)
        self.init(X.shape[1])
        opt = Adam(self.lr)
        en_iyi, en_p, bekle, gecmis = np.inf, self._al(), 0, []
        for _ in range(self.epochs):
            sira = r.permutation(len(X))
            for s in range(0, len(X), self.batch):
                i = sira[s:s + self.batch]
                _, g = self.loss_grad(X[i], y[i], None if sw is None else sw[i])
                self._koy(opt.step(self._al(), g))
            k = bce_loss(self.predict_logit(X_es), y_es)
            gecmis.append(k)
            if k < en_iyi - 1e-6:
                en_iyi, en_p, bekle = k, self._al(), 0
            else:
                bekle += 1
                if bekle >= self.patience:
                    break
        self._koy(en_p)
        return gecmis

    def predict_proba(self, X):
        return sigmoid(self.predict_logit(X))


class LogisticRegression(_Taban):
    """p = σ(Xw + b); kayıp = BCE + l2/2 ‖w‖²."""

    PARAM = ("w", "b")

    def init(self, d):
        self.w = np.zeros(d)
        self.b = 0.0

    def predict_logit(self, X):
        return X @ self.w + self.b

    def loss_grad(self, X, y, sw=None):
        z = self.predict_logit(X)
        w = np.ones(len(y)) if sw is None else sw
        W = w.sum()
        kayip = float((w * (np.logaddexp(0.0, z) - y * z)).sum() / W + 0.5 * self.l2 * (self.w @ self.w))
        dz = w * (sigmoid(z) - y) / W
        return kayip, {"w": X.T @ dz + self.l2 * self.w, "b": float(dz.sum())}


class MLP(_Taban):
    """Tek gizli katmanlı ağ: h = tanh(XW1 + b1), z = h·W2 + b2."""

    PARAM = ("W1", "b1", "W2", "b2")

    def __init__(self, hidden=32, **k):
        super().__init__(**k)
        self.hidden = hidden

    def init(self, d):
        r = np.random.default_rng(self.seed)
        self.W1 = r.normal(0, np.sqrt(1.0 / d), (d, self.hidden))
        self.b1 = np.zeros(self.hidden)
        self.W2 = r.normal(0, np.sqrt(1.0 / self.hidden), self.hidden)
        self.b2 = 0.0

    def _ileri(self, X):
        h = np.tanh(X @ self.W1 + self.b1)
        return h, h @ self.W2 + self.b2

    def predict_logit(self, X):
        return self._ileri(X)[1]

    def loss_grad(self, X, y, sw=None):
        h, z = self._ileri(X)
        w = np.ones(len(y)) if sw is None else sw
        W = w.sum()
        kayip = float((w * (np.logaddexp(0.0, z) - y * z)).sum() / W
                      + 0.5 * self.l2 * ((self.W1 ** 2).sum() + (self.W2 ** 2).sum()))
        dz = w * (sigmoid(z) - y) / W
        dW2 = h.T @ dz + self.l2 * self.W2
        db2 = float(dz.sum())
        dh = np.outer(dz, self.W2) * (1.0 - h ** 2)
        dW1 = X.T @ dh + self.l2 * self.W1
        db1 = dh.sum(0)
        return kayip, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


class Platt:
    """p = σ(a·z + b); Platt'ın düzleştirilmiş hedefleriyle Newton yöntemi."""

    def __init__(self):
        self.a, self.b = 1.0, 0.0

    def fit(self, z, y, iter_=100):
        z, y = np.asarray(z, float), np.asarray(y, float)
        n_pos, n_neg = y.sum(), len(y) - y.sum()
        t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
        a, b = 0.0, float(np.log((n_neg + 1) / (n_pos + 1)) * -1)

        def kayip(a, b):
            f = a * z + b
            return float((np.logaddexp(0, f) - t * f).sum())

        for _ in range(iter_):
            p = sigmoid(a * z + b)
            g = np.array([((p - t) * z).sum(), (p - t).sum()])
            s = p * (1 - p)
            H = np.array([[(s * z * z).sum(), (s * z).sum()], [(s * z).sum(), s.sum()]]) + 1e-12 * np.eye(2)
            adim = np.linalg.solve(H, g)
            k0, oran = kayip(a, b), 1.0
            while oran > 1e-8 and kayip(a - oran * adim[0], b - oran * adim[1]) > k0 + 1e-12:
                oran /= 2
            a, b = a - oran * adim[0], b - oran * adim[1]
            if np.abs(oran * adim).max() < 1e-10:
                break
        self.a, self.b = float(a), float(b)
        return self

    def predict(self, z):
        return sigmoid(self.a * np.asarray(z, float) + self.b)
