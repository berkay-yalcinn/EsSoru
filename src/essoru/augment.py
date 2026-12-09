"""Train sorularından veri artırma: soru = kendisi, tür değiştirme, olumsuzlama ve ilgisiz negatifler."""

import os
import random
import re

from essoru.features import content_words, has_negation, strip_politeness
from essoru.qtype import KANONIK, question_type, swap_type
from essoru.text import normalize, turkish_lower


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


_SORU_EKI = re.compile(r"^m[ıiuü](y[ıiuü]m|s[ıiuü]n|y[ıiuü]z|s[ıiuü]n[ıiuü]z|d[ıiuü]r|yd[ıiuü]|ym[ıiuü]ş)?$")
# Kökü ünsüzle bittiği kesin olan biçimler: ünlüden sonra -l/-n (edilgen, dönüşlü) ve birkaç sık fiil.
_YOR = re.compile(r"^(.*[aeıioöuü][ln]|gerek)([ıiuü])yor(.*)$")
_GENIS = re.compile(r"^(.*[aeıioöuü][ln]|gerek)[ıiuü]r$")
_YETERLIK = re.compile(r"^(.+)([ae])bil[ıi]r$")
_YETERLIK_YOR = re.compile(r"^(.+)([ae])bil[ıi]yor(.*)$")
_SOZLUK = {"istiyor": "istemiyor", "bekliyor": "beklemiyor", "arıyor": "aramıyor", "işliyor": "işlemiyor",
           "etkiliyor": "etkilemiyor"}
_ISIM_ISTISNA = {"nasıl", "gelir"}
_KALIN = set("aıou")


def _ek(kok: str) -> str:
    """Kökün son ünlüsüne göre olumsuz geniş zaman eki."""
    for h in reversed(kok):
        if h in "aeıioöuü":
            return "maz" if h in _KALIN else "mez"
    return "mez"


def _olumsuzla_kelime(k: str) -> str | None:
    """Tek bir yüklemi kurala göre olumsuz yapar; kural yoksa None."""
    lk = turkish_lower(k)
    if has_negation(lk):
        return None
    if lk == "var":
        return "yok"
    for a, b in _SOZLUK.items():
        if lk.startswith(a):
            c = len(os.path.commonprefix([a, b]))
            return k[:c] + b[c:] + k[len(a):]
    m = _YETERLIK_YOR.match(lk)
    if m and len(m.group(1)) >= 2:
        n = len(m.group(1)) + 1
        dar = "ı" if m.group(2) == "a" else "i"
        return k[:n] + "m" + dar + "yor" + k[n + 7:]
    m = _YETERLIK.match(lk)
    if m and len(m.group(1)) >= 2:
        n = len(m.group(1))
        return k[:n + 1] + _ek(m.group(1))
    m = _YOR.match(lk)
    if m and len(m.group(1)) >= 2:
        n = len(m.group(1))
        return k[:n] + "m" + k[n:]
    m = _GENIS.match(lk)
    if m and lk not in _ISIM_ISTISNA and len(m.group(1)) >= 2:
        kok = m.group(1)
        return k[:len(kok)] + _ek(kok)
    return None


def negate_question(q: str) -> str | None:
    """Soru ekinden önceki (yoksa son) yüklemi olumsuzlar; uygulanamazsa None."""
    kel = list(re.finditer(r"\w+", q))
    if not kel:
        return None
    hedef, ek = len(kel) - 1, None
    for i in range(len(kel) - 1, 0, -1):
        if _SORU_EKI.match(turkish_lower(kel[i].group())):
            hedef, ek = i - 1, kel[i]
            break
    m = kel[hedef]
    yeni = _olumsuzla_kelime(m.group())
    if yeni is None:
        return None
    out = q[:m.start()] + yeni + q[m.end():(ek.start() if ek else len(q))]
    if ek:
        out += _uyumla(ek.group(), yeni) + q[ek.end():]
    return out


_DAR = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}


def _uyumla(ek: str, onceki: str) -> str:
    """Soru ekinin dar ünlülerini önceki kelimenin son ünlüsüne uydurur."""
    son = next((h for h in reversed(turkish_lower(onceki)) if h in _DAR), None)
    if son is None:
        return ek
    return "".join(_DAR[son] if h in "ıiuü" else h for h in ek)


def negation_negatives(sorular: list[str], n: int, seed: int) -> list[tuple[str, str, int]]:
    """Yüklemi olumsuzlanmış soruyla zor negatif üretir ('yapılır mı' → 'yapılmaz mı')."""
    r = random.Random(seed)
    out = []
    for q in sorted(set(sorular)):
        y = negate_question(q)
        if y and normalize(y) != normalize(q):
            out.append((q, y, 0))
    r.shuffle(out)
    return out[:n]


def truncation_negatives(sorular: list[str], n: int, seed: int) -> list[tuple[str, str, int]]:
    """Sorunun ilk bir ya da iki bitişik içerik kelimesinden oluşan kısa girdiyle zor negatif üretir."""
    r = random.Random(seed)
    out = []
    for q in sorted(set(sorular)):
        t = strip_politeness(q).split()
        ic = content_words(q)
        if len(ic) < 2:
            continue
        i = next(j for j, w in enumerate(t) if w in ic)
        iki = i + 1 < len(t) and t[i + 1] in ic and r.random() < 0.5
        out.append((" ".join(t[i:i + 2] if iki else t[i:i + 1]), q, 0))
    r.shuffle(out)
    return out[:n]


def _buyuk(h: str) -> str:
    """Türkçe büyük harf (i → İ, ı → I)."""
    return {"i": "İ", "ı": "I"}.get(h, h.upper())


_SIRA = ["birinci", "ikinci", "üçüncü", "dördüncü", "beşinci", "altıncı", "yedinci", "sekizinci"]


def number_change_negatives(sorular: list[str], n: int, seed: int) -> list[tuple[str, str, int]]:
    """Sorudaki ilk sayıyı ya da sıra sayısını başka bir değerle değiştirerek zor negatif üretir."""
    r = random.Random(seed)
    out = []
    for q in sorted(set(sorular)):
        m = re.search(r"\d+", q)
        if m:
            eski = int(m.group())
            yeni = r.choice([x for x in range(1, 10) if x != eski])
            out.append((q, q[:m.start()] + str(yeni) + q[m.end():], 0))
            continue
        for k in re.finditer(r"\w+", q):
            low = turkish_lower(k.group())
            sira = next((s for s in _SIRA if low.startswith(s)), None)
            if sira:
                yeni = r.choice([s for s in _SIRA if s != sira])
                kelime = yeni + low[len(sira):]
                kelime = _buyuk(kelime[0]) + kelime[1:] if k.group()[0].isupper() else kelime
                out.append((q, q[:k.start()] + kelime + q[k.end():], 0))
                break
    r.shuffle(out)
    return out[:n]


def substitution_negatives(sorular: list[str], n: int, seed: int) -> list[tuple[str, str, int]]:
    """İlk içerik kelimesini başka bir sorunun ilk içerik kelimesiyle değiştirerek zor negatif üretir."""
    r = random.Random(seed)
    ilk = {}
    for q in sorted(set(sorular)):
        ic = content_words(q)
        for k in re.finditer(r"\w+", q):
            if turkish_lower(k.group()) in ic:
                ilk[q] = k
                break
    havuz = sorted({turkish_lower(k.group()) for k in ilk.values()})
    out = []
    for q, k in ilk.items():
        ic = content_words(q)
        secenek = [w for w in havuz if w not in ic and w[:4] != turkish_lower(k.group())[:4]]
        if not secenek:
            continue
        w = r.choice(secenek)
        w = _buyuk(w[0]) + w[1:] if k.group()[0].isupper() else w
        out.append((q, q[:k.start()] + w + q[k.end():], 0))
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
