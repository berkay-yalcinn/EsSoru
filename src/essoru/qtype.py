"""Soru türü tespiti (ne zaman / nerede / kim / nasıl / kaç / neden / hangi / ne / mı) ve kalıp değiştirme."""

import re

from essoru.text import words

# Öncelik sırası: ilk eşleşen tür kazanır.
TURLER = ("zaman", "yer", "kim", "neden", "nasil", "miktar", "hangi", "ne", "mi", "diger")

_MI = re.compile(r"^m[ıiuü](y[ıiuü]m|s[ıiuü]n|d[ıiuü]r|y[ıiuü]z|s[ıiuü]n[ıiuü]z|yd[ıiuü]|ş)?$")
_MI_BITISIK = re.compile(r"..m[ıiuü](y[ıiuü]m|y[ıiuü]z|s[ıiuü]n|d[ıiuü]r)$")


def _kalip_bul(w: list[str]) -> list[tuple[int, int, str]]:
    """Kelime listesindeki soru kalıplarını (başlangıç, bitiş, tür) olarak bulur."""
    out = []
    n = len(w)
    for i, k in enumerate(w):
        sonraki = w[i + 1] if i + 1 < n else ""
        if k == "ne" and sonraki in ("zaman", "vakit"):
            out.append((i, i + 2, "zaman"))
        elif k == "hangi" and sonraki.startswith(("tarih", "gün", "saat", "ay", "dönem")):
            out.append((i, i + 2, "zaman"))
        elif k in ("kaçta", "kaçtan", "kaçına") or (k == "saat" and sonraki.startswith("kaç")):
            out.append((i, i + 1 if k != "saat" else i + 2, "zaman"))
        elif k.startswith("nere") or k.startswith("neresi"):
            out.append((i, i + 1, "yer"))
        elif k in ("kim", "kime", "kimin", "kimden", "kimi", "kimdir", "kimle", "kiminle") or k.startswith("kimler"):
            out.append((i, i + 1, "kim"))
        elif k in ("neden", "niçin", "niye", "nedeni") or (k == "ne" and sonraki == "için"):
            out.append((i, i + 1 if k != "ne" else i + 2, "neden"))
        elif k.startswith("nasıl") or (k == "ne" and sonraki.startswith("şekil")) or (k == "hangi" and sonraki.startswith("yol")):
            out.append((i, i + 1 if k.startswith("nasıl") else i + 2, "nasil"))
        elif k in ("kaç", "kaçar", "kaçıncı", "kaçtır") or (k == "ne" and sonraki == "kadar"):
            out.append((i, i + 1 if k != "ne" else i + 2, "miktar"))
        elif k in ("hangi", "hangisi", "hangileri") or k.startswith("hangi"):
            out.append((i, i + 1, "hangi"))
        elif k in ("ne", "nedir", "neler", "nelerdir", "neyi", "neye", "neyin", "nelere"):
            out.append((i, i + 1, "ne"))
        elif _MI.match(k) or _MI_BITISIK.search(k):
            out.append((i, i + 1, "mi"))
    return out


def question_type(metin: str) -> str:
    """Sorunun baskın türü; hiçbir kalıp yoksa 'diger'."""
    bulunan = {t for _, _, t in _kalip_bul(words(metin))}
    for t in TURLER:
        if t in bulunan:
            return t
    return "diger"


def question_types(metin: str) -> set[str]:
    return {t for _, _, t in _kalip_bul(words(metin))}


# Kalıp değiştirmede kullanılan kanonik ifadeler.
KANONIK = {"zaman": "ne zaman", "yer": "nerede", "kim": "kim", "neden": "neden", "nasil": "nasıl",
           "miktar": "kaç", "hangi": "hangi"}


def swap_type(metin: str, hedef: str) -> str | None:
    """Sorunun ilk soru kalıbını hedef türün kanonik ifadesiyle değiştirir; uygun kalıp yoksa None."""
    w = words(metin)
    for i, j, t in _kalip_bul(w):
        if t in KANONIK and t != hedef:
            return " ".join(w[:i] + KANONIK[hedef].split() + w[j:])
    return None
