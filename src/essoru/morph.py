"""Morfem sınırı değerlendirmesi."""

import csv
from pathlib import Path

EOW = "</w>"


def boundaries(parcalar: list[str]) -> set[int]:
    """Parçalar arasındaki iç sınırların karakter konumlarını döndürür."""
    konum = 0
    sinir = set()
    for p in parcalar[:-1]:
        konum += len(p.replace(EOW, ""))
        sinir.add(konum)
    return sinir


def boundary_scores(altin: dict[str, list[str]], tahmin: dict[str, list[str]]) -> tuple[float, float, float, float]:
    """Mikro sınır kesinliği, duyarlılığı, F1 ve birebir doğru kelime oranı."""
    dp = yp = yn = 0
    tam = 0
    for kelime, seg in altin.items():
        a = boundaries(seg)
        t = boundaries(tahmin[kelime])
        dp += len(a & t)
        yp += len(t - a)
        yn += len(a - t)
        tam += int(a == t)
    p = dp / (dp + yp) if dp + yp else 0.0
    r = dp / (dp + yn) if dp + yn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, tam / max(1, len(altin))


def load_morph_set(yol: Path) -> list[tuple[str, list[str], str]]:
    """Elle hazırlanmış morfem setini (kelime, bölümler, tür) olarak okur."""
    with open(yol, encoding="utf-8") as f:
        return [(s["kelime"], s["bolme"].split("|"), s["tur"]) for s in csv.DictReader(f, delimiter="\t")]
