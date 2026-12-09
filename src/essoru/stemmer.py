"""Kural tabanlı Türkçe kök bulucu: sözlüksüz, sondan en uzun eki soyarak ilerler."""

import re

from essoru.text import turkish_lower

_U = "[ıiuü]"
_A = "[ae]"
# Ek biçimleri ünlü uyumu karakter sınıflarıyla; uzun olan önce denenir.
_EK_KALIPLARI = [
    # iyelik + hâl birleşimleri ve kişi ekleri
    f"{_U}m{_U}zd{_A}n", f"{_U}n{_U}zd{_A}n", f"l{_A}r{_U}nd{_A}n", f"s{_U}nd{_A}n", f"s{_U}nd{_A}",
    f"{_U}m{_U}z", f"{_U}n{_U}z", f"s{_U}n{_U}z", f"l{_A}r{_U}", f"s{_U}n{_U}", f"s{_U}n",
    f"m{_U}z", f"n{_U}z", f"y{_U}m", f"y{_U}z",
    # zaman ve kip (kişi ekiyle birlikte)
    f"d{_U}m", f"t{_U}m", f"d{_U}k", f"t{_U}k", f"d{_U}n{_U}z", f"yor{_U}m", f"yor{_U}z", f"m{_U}ş{_U}m",
    f"{_U}yor", "yor", f"{_A}c{_A}k", f"{_A}c{_A}ğ", f"m{_U}ş", f"d{_U}", f"t{_U}", f"m{_A}z", f"m{_A}k",
    f"{_A}bil", f"y{_A}bil", f"{_A}m{_A}z", f"y{_A}c{_A}k", f"d{_U}ğ", f"t{_U}ğ", f"y{_A}n", f"s{_A}m", f"s{_A}",
    # hâl ekleri
    f"d{_A}n", f"t{_A}n", f"n{_U}n", f"d{_A}", f"t{_A}", f"n{_A}", f"y{_A}", f"y{_U}", f"n{_U}", f"l{_A}",
    f"yl{_A}", f"k{_U}",
    # çokluk, ek-eylem, soru
    f"l{_A}r", f"d{_U}r", f"t{_U}r", f"m{_U}",
    # tek ünlülü ekler en son
    f"{_U}m", f"{_U}n", f"{_U}z", f"{_U}r", f"{_A}r", f"s{_U}",
]
_TEK_UNLU = re.compile(f"(?:{_U}|{_A})$")
_EKLER = [re.compile(f"(?:{k})$") for k in sorted(_EK_KALIPLARI, key=len, reverse=True)]
_UNLU = set("aeıioöuü")
_YUMUSAK = {"b": "p", "c": "ç", "d": "t", "ğ": "k", "g": "k"}
EN_KISA = 3


def _uygun(kok: str, en_kisa: int = EN_KISA) -> bool:
    return len(kok) >= en_kisa and any(h in _UNLU for h in kok)


def _yumusak_mi(kok: str) -> bool:
    """Kök, ünlüyle başlayan ekten önce yumuşamış bir ünsüzle mi bitiyor (kitab-, reng-)."""
    return len(kok) >= 2 and kok[-1] in _YUMUSAK and (kok[-2] in _UNLU or (kok[-1] == "g" and kok[-2] == "n"))


def _soy(k: str, ek, sozluk, en_kisa: int = EN_KISA) -> str | None:
    """Tek bir eki soyar; uygun değilse None."""
    m = ek.search(k)
    if not m or m.start() == 0:
        return None
    aday = k[:m.start()]
    if not _uygun(aday, en_kisa):
        return None
    yumusak = m.group()[0] in _UNLU and _yumusak_mi(aday)
    if ek is _TEK_UNLU and not yumusak and not (sozluk and aday in sozluk):
        return None
    # Ünlüyle başlayan ek soyulunca yumuşamış son ünsüz geri sertleşir.
    return aday[:-1] + _YUMUSAK[aday[-1]] if yumusak else aday


def strip_chain(kelime: str, sozluk: set[str] | None = None) -> list[str]:
    """Her adımda en uzun eki soyan zincir (ilk eleman kelimenin kendisi)."""
    k = turkish_lower(kelime)
    zincir = [k]
    while True:
        for ek in _EKLER + [_TEK_UNLU]:
            aday = _soy(k, ek, sozluk)
            if aday is not None:
                k = aday
                zincir.append(k)
                break
        else:
            return zincir


def candidates(kelime: str, sozluk: set[str] | None = None, derinlik: int = 6) -> set[str]:
    """Herhangi bir sırayla ek soyarak ulaşılabilen bütün aday kökler."""
    k = turkish_lower(kelime)
    out, sinir = {k}, {k}
    for _ in range(derinlik):
        yeni = set()
        for x in sinir:
            for ek in _EKLER + [_TEK_UNLU]:
                aday = _soy(x, ek, sozluk, en_kisa=2)
                if aday is not None and aday not in out:
                    yeni.add(aday)
        if not yeni:
            break
        out |= yeni
        sinir = yeni
    return out


def _bilinir(c: str, sozluk: set[str]) -> bool:
    """Aday sözlükte kendisi ya da mastarı (-mak/-mek) olarak geçiyor mu."""
    if c + "mak" in sozluk or c + "mek" in sozluk:
        return True
    return len(c) >= EN_KISA and c in sozluk


def stem(kelime: str, sozluk: set[str] | None = None) -> str:
    """Kelimenin kökü; kök en az 3 harf (mastarı sözlükte olan fiillerde 2) ve bir ünlü içerir.

    Sözlük verilirse bütün soyma yollarındaki adaylardan sözlükte kendisi ya da mastarı geçen en kısa
    olan seçilir; böylece 'üniversite' gibi ekle biten gövdeler aşırı soyulmaz. Sözlük yoksa en uzun ek
    zincirinin sonu döner.
    """
    if sozluk is None:
        return strip_chain(kelime)[-1]
    bilinen = [c for c in candidates(kelime, sozluk) if _bilinir(c, sozluk)]
    return min(bilinen, key=lambda c: (len(c), c)) if bilinen else turkish_lower(kelime)
