"""İşlenmiş veriden eğitim korpuslarını kurar (yalnızca train ve izin verilen ham metin)."""

import csv
import random
from pathlib import Path

from essoru.text import normalize

KORPUSLAR = ("soru", "soru+tapaco", "soru+leipzig")


def read_tsv(yol: Path) -> list[dict]:
    with open(yol, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL))


def pairs(proc: Path, bolum: str) -> list[dict]:
    """Bir bölümün çiftleri; etiket tamsayıya çevrilir."""
    satir = read_tsv(proc / f"pairs_{bolum}.tsv")
    for s in satir:
        s["label"] = int(s["label"])
    return satir


def turkqp_questions(proc: Path, bolum: str) -> list[str]:
    """Bölümdeki benzersiz özgün sorular, sıralı."""
    s = set()
    for p in pairs(proc, bolum):
        s.add(p["q1"])
        s.add(p["q2"])
    return sorted(s)


def tqp_sentences(proc: Path) -> list[str]:
    s = set()
    for p in read_tsv(proc / "tqp_pairs.tsv"):
        s.add(p["s1"])
        s.add(p["s2"])
    return sorted(s)


def tapaco_sentences(proc: Path) -> list[str]:
    return sorted({p["cumle"] for p in read_tsv(proc / "tapaco_tr.tsv")})


def leipzig_sample(proc: Path, n_toplam: int, seed: int = 42) -> list[str]:
    """Üç Leipzig kaynağından eşit sayıda, seed'li örneklem."""
    r = random.Random(seed)
    out = []
    for k in ("web", "news", "wiki"):
        satir = (proc / f"leipzig_{k}.txt").read_text(encoding="utf-8").splitlines()
        if n_toplam and n_toplam // 3 < len(satir):
            satir = r.sample(satir, n_toplam // 3)
        out.extend(satir)
    return out


def _tekil(cumleler) -> list[str]:
    gorulen, out = set(), []
    for c in cumleler:
        n = normalize(c)
        if n and n not in gorulen:
            gorulen.add(n)
            out.append(c)
    return out


def build_corpus(proc: Path, ad: str, alan_tekrar: int = 1, leipzig_n: int = 30_000, seed: int = 42,
                 tapaco_n: int = 0) -> list[str]:
    """Adı verilen korpusu kurar; TurkQP train soruları alan_tekrar kez tekrarlanır.

    tapaco_n > 0 ise TaPaCo'dan seed'li örneklem alınır.
    """
    assert ad in KORPUSLAR, ad
    alan = turkqp_questions(proc, "train")
    ek = tqp_sentences(proc)
    if ad == "soru+tapaco":
        tp = tapaco_sentences(proc)
        if tapaco_n and tapaco_n < len(tp):
            tp = random.Random(seed).sample(tp, tapaco_n)
        ek = ek + tp
    elif ad == "soru+leipzig":
        ek = ek + leipzig_sample(proc, leipzig_n, seed)
    return alan * alan_tekrar + _tekil(ek)
