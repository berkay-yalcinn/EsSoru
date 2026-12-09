"""Train sorularından veri artırma: soru = kendisi, tür değiştirme ve ilgisiz negatifler."""

import random

from essoru.features import content_words
from essoru.qtype import KANONIK, question_type, swap_type
from essoru.text import normalize


def self_pairs(sorular: list[str], n: int, seed: int) -> list[tuple[str, str, int]]:
    """Soru = kendisi pozitifleri; birebir aynı sorunun düşük puan almasını önler."""
    r = random.Random(seed)
    s = sorted(set(sorular))
    sec = r.sample(s, min(n, len(s)))
    return [(q, q, 1) for q in sec]


def type_swap_negatives(sorular: list[str], n: int, seed: int) -> list[tuple[str, str, int]]:
    """Soru kalıbını başka türle değiştirerek zor negatif üretir ('ne zaman' → 'nerede')."""
    r = random.Random(seed)
    out = []
    for q in sorted(set(sorular)):
        t = question_type(q)
        if t not in KANONIK:
            continue
        hedef = r.choice(sorted(k for k in KANONIK if k != t))
        y = swap_type(q, hedef)
        if y and normalize(y) != normalize(q):
            out.append((q, y, 0))
    r.shuffle(out)
    return out[:n]


def _bilesenler(ciftler) -> dict[str, str]:
    """'Aynı' bağlantılarıyla bağlı soruların bileşen kökleri."""
    ebeveyn: dict[str, str] = {}

    def bul(x):
        ebeveyn.setdefault(x, x)
        while ebeveyn[x] != x:
            ebeveyn[x] = ebeveyn[ebeveyn[x]]
            x = ebeveyn[x]
        return x

    for c in ciftler:
        if int(c["label"]) == 1:
            ra, rb = bul(normalize(c["q1"])), bul(normalize(c["q2"]))
            if ra != rb:
                ebeveyn[max(ra, rb)] = min(ra, rb)
    return {k: bul(k) for k in list(ebeveyn)}


def unrelated_negatives(sorular: list[str], ciftler, n: int, seed: int) -> list[tuple[str, str, int]]:
    """Aynı türden, ortak içerik kelimesi olmayan ve 'aynı' bağıyla bağlı olmayan gerçek soru çiftleri."""
    r = random.Random(seed)
    bil = _bilesenler(ciftler)
    etiketli = {frozenset((normalize(c["q1"]), normalize(c["q2"]))) for c in ciftler}
    tur_grubu: dict[str, list[str]] = {}
    for q in sorted(set(sorular)):
        t = question_type(q)
        if t != "diger" and content_words(q):
            tur_grubu.setdefault(t, []).append(q)
    adaylar = []
    for t in sorted(tur_grubu):
        g = tur_grubu[t]
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g[i], g[j]
                na, nb = normalize(a), normalize(b)
                if content_words(a) & content_words(b):
                    continue
                if bil.get(na, na) == bil.get(nb, nb) or frozenset((na, nb)) in etiketli:
                    continue
                adaylar.append((a, b, 0))
    return r.sample(adaylar, min(n, len(adaylar)))
