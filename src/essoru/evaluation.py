"""Değerlendirme: eşik, zor çiftler, değişmezlik, tutarlılık ve tanı setleri."""

from collections import defaultdict

import numpy as np

from essoru.metrics import accuracy, prf, wilson
from essoru.text import turkish_lower

ZOR_FARKLI_ESIK = 0.25
ZOR_AYNI_ESIK = 0.15

PERTURBATIONS = [
    ("'Merhaba,' önek", lambda q: "Merhaba, " + q),
    ("'İyi günler,' önek", lambda q: "İyi günler, " + q),
    ("'teşekkürler' sonek", lambda q: q.rstrip(" ?") + " teşekkürler"),
    ("'acaba?' sonek", lambda q: q.rstrip(" ?") + " acaba?"),
    ("küçük harf", turkish_lower),
]


def _jac(n1: str, n2: str) -> float:
    a, b = set(n1.split()), set(n2.split())
    return len(a & b) / len(a | b) if a | b else 0.0


def best_threshold(y, p) -> float:
    """Doğruluğu en yükselten eşik; eşitlikte 0,5'e en yakın olan."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    u = np.unique(p)
    aday = np.concatenate([[u[0] - 1e-9], (u[1:] + u[:-1]) / 2, [u[-1] + 1e-9], [0.5]])
    en, en_t = -1.0, 0.5
    for t in aday:
        a = float(((p > t).astype(int) == y).mean())
        if a > en + 1e-12 or (abs(a - en) <= 1e-12 and abs(t - 0.5) < abs(en_t - 0.5)):
            en, en_t = a, float(t)
    return en_t


def threshold_metrics(y, p, esik: float) -> dict:
    y = np.asarray(y).astype(int)
    t = (np.asarray(p) > esik).astype(int)
    pr, rc, f1 = prf(y, t)
    k = int((y == t).sum())
    lo, hi = wilson(k, len(y))
    return {"acc": accuracy(y, t), "acc_alt": lo, "acc_ust": hi, "p": pr, "r": rc, "f1": f1, "n": len(y)}


def hard_masks(ciftler) -> dict:
    """Önceden tanımlanmış zor 'farklı' ve zor 'aynı' çift maskeleri."""
    j = np.array([_jac(c["n1"], c["n2"]) for c in ciftler])
    y = np.array([int(c["label"]) for c in ciftler])
    return {"zor_farkli": (y == 0) & (j >= ZOR_FARKLI_ESIK), "zor_ayni": (y == 1) & (j <= ZOR_AYNI_ESIK),
            "jaccard": j}


def rate(mask_dogru) -> dict:
    """Doğru oranı ve Wilson aralığı."""
    m = np.asarray(mask_dogru, dtype=bool)
    k, n = int(m.sum()), len(m)
    lo, hi = wilson(k, n)
    return {"oran": k / n if n else float("nan"), "k": k, "n": n, "alt": lo, "ust": hi}


def invariance(puanlayici, ciftler, esik: float) -> tuple[float, dict]:
    """Her çiftte iki tarafa sırayla bozulma uygulanır; kararın değişmediği oran."""
    taban = [(c["q1"], c["q2"]) for c in ciftler]
    k0 = puanlayici.score(taban) > esik
    ayrinti = {}
    hepsi = []
    for ad, f in PERTURBATIONS:
        bozuk = [(f(a), b) for a, b in taban] + [(a, f(b)) for a, b in taban]
        k = puanlayici.score(bozuk) > esik
        ayni = k == np.concatenate([k0, k0])
        ayrinti[ad] = float(ayni.mean())
        hepsi.append(ayni)
    return float(np.concatenate(hepsi).mean()), ayrinti


def consistency_excess(puanlayici, ciftler) -> float:
    """'Aynı' çiftlerden puanı sorularından birinin kendisiyle aldığı puanı geçenlerin oranı."""
    poz = [c for c in ciftler if int(c["label"]) == 1]
    if not poz:
        return float("nan")
    p = puanlayici.score([(c["q1"], c["q2"]) for c in poz])
    pa = puanlayici.score([(c["q1"], c["q1"]) for c in poz])
    pb = puanlayici.score([(c["q2"], c["q2"]) for c in poz])
    return float((p > np.minimum(pa, pb) + 1e-12).mean())


def diag_accuracy(puanlayici, satirlar, esik: float) -> dict:
    """Tanı setinde tür başına doğruluk."""
    p = puanlayici.score([(s["q1"], s["q2"]) for s in satirlar])
    t = (p > esik).astype(int)
    out = defaultdict(lambda: {"dogru": 0, "n": 0})
    for s, ti, pi in zip(satirlar, t, p):
        d = out[s["tur"]]
        d["n"] += 1
        d["dogru"] += int(ti == int(s["label"]))
        d.setdefault("puanlar", []).append(float(pi))
    for d in out.values():
        d["acc"] = d["dogru"] / d["n"]
        d["ort_puan"] = float(np.mean(d.pop("puanlar")))
    return dict(out)
