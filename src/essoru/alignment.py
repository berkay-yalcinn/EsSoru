"""Kelime hizalamalı çift modeli (decomposable attention), NumPy ile elle türetilmiş gradyanla.

Kelime vektörleri sabittir (seçilen embedding); öğrenilen yalnızca hizalama, karşılaştırma ve çıkış katmanıdır.
"""

import numpy as np

from essoru.models import Adam, sigmoid


def _softmax(E: np.ndarray) -> np.ndarray:
    E = E - E.max(axis=1, keepdims=True)
    P = np.exp(E)
    return P / P.sum(axis=1, keepdims=True)


class DecomposableAttention:
    """F: hizalama izdüşümü, G: karşılaştırma, çıkış: [va+vb, va⊙vb, |va−vb|] üzerinde doğrusal; simetriktir."""

    def __init__(self, d: int, h: int = 64, l2: float = 1e-4, lr: float = 0.002, epochs: int = 30,
                 batch: int = 32, patience: int = 5, seed: int = 42):
        self.d, self.h, self.l2, self.lr = d, h, l2, lr
        self.epochs, self.batch, self.patience, self.seed = epochs, batch, patience, seed
        r = np.random.default_rng(seed)
        self.p = {"Wf": r.normal(0, 1 / np.sqrt(d), (d, h)), "bf": np.zeros(h),
                  "Wg": r.normal(0, 1 / np.sqrt(2 * d), (2 * d, h)), "bg": np.zeros(h),
                  "w": r.normal(0, 1 / np.sqrt(3 * h), 3 * h), "b": np.zeros(1)}

    # ---------- ileri ----------
    def _ileri(self, A, B):
        p = self.p
        Fa, Fb = np.tanh(A @ p["Wf"] + p["bf"]), np.tanh(B @ p["Wf"] + p["bf"])
        E = Fa @ Fb.T
        Pa, Pb = _softmax(E), _softmax(E.T)
        beta, alpha = Pa @ B, Pb @ A
        Xa, Xb = np.hstack([A, beta]), np.hstack([B, alpha])
        Ca, Cb = np.tanh(Xa @ p["Wg"] + p["bg"]), np.tanh(Xb @ p["Wg"] + p["bg"])
        va, vb = Ca.mean(0), Cb.mean(0)
        z = np.concatenate([va + vb, va * vb, np.abs(va - vb)])
        logit = float(z @ p["w"] + p["b"][0])
        return logit, (Fa, Fb, Pa, Pb, Xa, Xb, Ca, Cb, va, vb, z)

    def logit(self, A, B) -> float:
        return self._ileri(A, B)[0]

    def predict_proba(self, ciftler) -> np.ndarray:
        return sigmoid(np.array([self.logit(A, B) for A, B in ciftler]))

    def predict_logit(self, ciftler) -> np.ndarray:
        return np.array([self.logit(A, B) for A, B in ciftler])

    # ---------- geri ----------
    def loss_grad(self, A, B, y: float) -> tuple[float, dict]:
        """Tek çiftin BCE kaybı (+ l2) ve bütün parametre gradyanları."""
        p = self.p
        logit, (Fa, Fb, Pa, Pb, Xa, Xb, Ca, Cb, va, vb, z) = self._ileri(A, B)
        q = 1.0 / (1.0 + np.exp(-logit))
        kayip = -(y * np.log(q + 1e-12) + (1 - y) * np.log(1 - q + 1e-12))
        kayip += 0.5 * self.l2 * sum(float(np.sum(p[k] ** 2)) for k in ("Wf", "Wg", "w"))
        g = {k: np.zeros_like(v) for k, v in p.items()}
        dl = q - y
        g["w"] = dl * z + self.l2 * p["w"]
        g["b"] = np.array([dl])
        dz = dl * p["w"]
        h = self.h
        d1, d2, d3 = dz[:h], dz[h:2 * h], dz[2 * h:]
        s = np.sign(va - vb)
        dva = d1 + d2 * vb + d3 * s
        dvb = d1 + d2 * va - d3 * s
        dUa = (np.ones_like(Ca) * dva / len(Ca)) * (1 - Ca ** 2)
        dUb = (np.ones_like(Cb) * dvb / len(Cb)) * (1 - Cb ** 2)
        g["Wg"] = Xa.T @ dUa + Xb.T @ dUb + self.l2 * p["Wg"]
        g["bg"] = dUa.sum(0) + dUb.sum(0)
        d = self.d
        dbeta = (dUa @ p["Wg"].T)[:, d:]
        dalpha = (dUb @ p["Wg"].T)[:, d:]
        dPa, dPb = dbeta @ B.T, dalpha @ A.T
        dE = Pa * (dPa - (dPa * Pa).sum(1, keepdims=True))
        dE += (Pb * (dPb - (dPb * Pb).sum(1, keepdims=True))).T
        dFa, dFb = dE @ Fb, dE.T @ Fa
        dVa, dVb = dFa * (1 - Fa ** 2), dFb * (1 - Fb ** 2)
        g["Wf"] = A.T @ dVa + B.T @ dVb + self.l2 * p["Wf"]
        g["bf"] = dVa.sum(0) + dVb.sum(0)
        return float(kayip), g

    # ---------- eğitim ----------
    def _ort_kayip(self, veri) -> float:
        z = np.array([self.logit(A, B) for A, B, _ in veri])
        y = np.array([t for _, _, t in veri], dtype=float)
        q = sigmoid(z)
        return float(-np.mean(y * np.log(q + 1e-12) + (1 - y) * np.log(1 - q + 1e-12)))

    def fit(self, egitim, erken) -> "DecomposableAttention":
        """Mini-batch Adam; erken durma kümesinin kaybı 'patience' dönem iyileşmezse durur."""
        r = np.random.default_rng(self.seed)
        opt = Adam(lr=self.lr)
        en_iyi, en_iyi_p, bekle = np.inf, {k: v.copy() for k, v in self.p.items()}, 0
        self.gecmis = []
        for _ in range(self.epochs):
            sira = r.permutation(len(egitim))
            for i in range(0, len(sira), self.batch):
                parca = [egitim[j] for j in sira[i:i + self.batch]]
                top = {k: np.zeros_like(v) for k, v in self.p.items()}
                for A, B, y in parca:
                    _, g = self.loss_grad(A, B, y)
                    for k in top:
                        top[k] += g[k]
                self.p = opt.step(self.p, {k: v / len(parca) for k, v in top.items()})
            k_es = self._ort_kayip(erken)
            self.gecmis.append(k_es)
            if k_es < en_iyi - 1e-4:
                en_iyi, en_iyi_p, bekle = k_es, {k: v.copy() for k, v in self.p.items()}, 0
            else:
                bekle += 1
                if bekle >= self.patience:
                    break
        self.p = en_iyi_p
        return self
