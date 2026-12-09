"""Elle yazılmış değerlendirme metrikleri."""

import math

import numpy as np


def accuracy(y, t) -> float:
    y, t = np.asarray(y), np.asarray(t)
    return float((y == t).mean()) if len(y) else float("nan")


def prf(y, t) -> tuple[float, float, float]:
    """Pozitif sınıf için kesinlik, duyarlılık ve F1."""
    y, t = np.asarray(y).astype(int), np.asarray(t).astype(int)
    dp = int(((y == 1) & (t == 1)).sum())
    yp = int(((y == 0) & (t == 1)).sum())
    yn = int(((y == 1) & (t == 0)).sum())
    p = dp / (dp + yp) if dp + yp else 0.0
    r = dp / (dp + yn) if dp + yn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _ortalama_sira(x) -> np.ndarray:
    """Eşitliklerde ortalama sıra veren 1 tabanlı sıralama."""
    x = np.asarray(x, dtype=float)
    sira = np.argsort(x, kind="mergesort")
    xs = x[sira]
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[sira[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def roc_auc(y, s) -> float:
    """Mann–Whitney istatistiğiyle ROC-AUC; eşitlikler yarım sayılır."""
    y = np.asarray(y).astype(int)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _ortalama_sira(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bootstrap_ci(fn, y, s, n: int = 1000, seed: int = 0, alfa: float = 0.05) -> tuple[float, float]:
    """Çiftleri yeniden örnekleyerek yüzdelik bootstrap aralığı."""
    y, s = np.asarray(y), np.asarray(s)
    r = np.random.default_rng(seed)
    deger = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        v = fn(y[i], s[i])
        if not (isinstance(v, float) and math.isnan(v)):
            deger.append(v)
    return float(np.quantile(deger, alfa / 2)), float(np.quantile(deger, 1 - alfa / 2))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Oran için Wilson skor aralığı."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    payda = 1 + z * z / n
    merkez = (p + z * z / (2 * n)) / payda
    yari = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / payda
    return max(0.0, merkez - yari), min(1.0, merkez + yari)


def controlled_auc(y, s, ortusme, sinirlar) -> tuple[float, list[dict]]:
    """Örtüşme dilimleri içinde AUC hesaplar, iki sınıfı olan dilimlerin ağırlıklı ortalamasını verir."""
    y, s, o = np.asarray(y).astype(int), np.asarray(s), np.asarray(ortusme)
    dilim_no = np.searchsorted(np.asarray(sinirlar), o, side="right")
    dilimler = []
    top = agirlik = 0.0
    for d in range(len(sinirlar) + 1):
        m = dilim_no == d
        n = int(m.sum())
        n_pos = int(y[m].sum()) if n else 0
        auc = roc_auc(y[m], s[m]) if n and 0 < n_pos < n else float("nan")
        dilimler.append({"dilim": d, "sayi": n, "pozitif": n_pos, "auc": auc})
        if not math.isnan(auc):
            top += auc * n
            agirlik += n
    return (top / agirlik if agirlik else float("nan")), dilimler


def spearman(x, y) -> float:
    """Ortalama sıralarla Spearman korelasyonu."""
    rx, ry = _ortalama_sira(x), _ortalama_sira(y)
    rx -= rx.mean()
    ry -= ry.mean()
    payda = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / payda) if payda else float("nan")


def reliability_bins(y, p, n: int = 10) -> tuple[list[dict], float]:
    """Eşit genişlikli olasılık dilimleri ve beklenen kalibrasyon hatası (ECE)."""
    y, p = np.asarray(y).astype(float), np.asarray(p, dtype=float)
    no = np.minimum((p * n).astype(int), n - 1)
    dilim = []
    ece = 0.0
    for d in range(n):
        m = no == d
        k = int(m.sum())
        if k == 0:
            continue
        ort_p, ort_y = float(p[m].mean()), float(y[m].mean())
        dilim.append({"alt": d / n, "ust": (d + 1) / n, "sayi": k, "ort_tahmin": ort_p, "gercek_oran": ort_y})
        ece += k / len(y) * abs(ort_p - ort_y)
    return dilim, float(ece)
