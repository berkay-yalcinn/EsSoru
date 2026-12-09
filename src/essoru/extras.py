"""Ek çift özellikleri: temel özellik çıkarıcıya eklenen sütunlar ve öncelik sırasıyla kayıtları."""

import numpy as np

from essoru.augment import number_change_negatives, substitution_negatives, truncation_negatives
from essoru.features import content_words, strip_politeness
from essoru.stemmer import stem


class EkOzellik:
    """Temel özellik çıkarıcının sütunlarına ek çift özellikleri ekler."""

    def __init__(self, taban, ekler: list[tuple[str, object]]):
        self.taban, self.ekler = taban, ekler
        self.names = list(taban.names) + [ad for ad, _ in ekler]
        self.vektor, self.tur_egilim = taban.vektor, taban.tur_egilim
        self._satir: dict = {}

    def features(self, q1: str, q2: str) -> np.ndarray:
        if (q1, q2) not in self._satir:
            ek = [float(fn(q1, q2)) for _, fn in self.ekler]
            self._satir[(q1, q2)] = np.concatenate([self.taban.features(q1, q2), ek])
        return self._satir[(q1, q2)]

    def matrix(self, ciftler) -> np.ndarray:
        if not ciftler:
            return np.zeros((0, len(self.names)))
        return np.stack([self.features(a, b) for a, b in ciftler])


# ---------- kök bulucu (#8) ----------

def kok_ozellikleri(k) -> list[tuple[str, object]]:
    """İçerik kelimelerinin kökleri üzerinden Jaccard ve tek tarafta kalan kök payı."""
    sozluk = set(k.emb.w2i)
    onbellek: dict[str, set[str]] = {}

    def kokler(q):
        if q not in onbellek:
            onbellek[q] = {stem(w, sozluk) for w in content_words(strip_politeness(q))}
        return onbellek[q]

    def jaccard(a, b):
        x, y = kokler(a), kokler(b)
        return len(x & y) / len(x | y) if x | y else 1.0

    def fark(a, b):
        x, y = kokler(a), kokler(b)
        return len(x ^ y) / len(x | y) if x | y else 0.0

    return [("kok_jaccard", jaccard), ("kok_fark_payi", fark)]


def kok_bilgi(k) -> list[str]:
    """Kök bulucunun morfem setinde ilk morfemi bulma doğruluğu (tür başına)."""
    from collections import Counter

    from essoru.morph import load_morph_set
    from essoru.paths import DIAG
    from essoru.report import fmt, md_table

    sozluk = set(k.emb.w2i)
    yontem = {"kök bulucu (embedding sözlüğüyle)": lambda w: stem(w, sozluk),
              "kök bulucu (sözlüksüz)": stem,
              "BPE ilk parça": lambda w: k.bpe.encode_word(w)[0].replace("</w>", "")}
    set_ = load_morph_set(DIAG / "morfem.tsv")
    turler = sorted({t for _, _, t in set_})
    satir = []
    for ad, fn in yontem.items():
        dogru, n = Counter(), Counter()
        for w, parca, t in set_:
            n[t] += 1
            dogru[t] += fn(w) == parca[0]
        satir.append([ad, fmt(sum(dogru.values()) / len(set_))] + [fmt(dogru[t] / n[t]) for t in turler])
    return ["### Kök bulucu: morfem setinde ilk morfem doğruluğu", "",
            md_table(["Yöntem", "Hepsi"] + turler, satir), "",
            "Set ses değişimini yüzey biçimiyle yazar (rengi → reng); kök bulucu sözlük biçimini verir (renk), "
            "bu yüzden o türde 0 alır. Yapım ekleri bilerek soyulmaz. Ek listesi ve aday seçme kuralı bu setteki "
            "hatalara bakılarak düzeltildi; bu nedenle buradaki doğruluk iyimserdir.", ""]


# ---------- KeNet (#9) ----------

def load_kenet(proc) -> tuple[dict[str, set[str]], set[tuple[str, str]]]:
    """Hazırlanmış KeNet tablolarını okur: lemma → synset kümesi ve zıt synset çiftleri."""
    import csv

    lemma: dict[str, set[str]] = {}
    zit: set[tuple[str, str]] = set()
    yol_l, yol_z = proc / "kenet_lemma.tsv", proc / "kenet_zit.tsv"
    if not yol_l.exists():
        return lemma, zit
    with open(yol_l, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="	"):
            lemma.setdefault(r["lemma"], set()).add(r["synset"])
    with open(yol_z, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="	"):
            zit.add((r["synset_a"], r["synset_b"]))
    return lemma, zit


def kenet_ozellikleri(k) -> list[tuple[str, object]]:
    """Tek tarafta kalan içerik kelimeleri arasında zıt anlam ve eş anlamla kapsanma oranı."""
    from essoru.paths import PROC

    lemma, zit = load_kenet(PROC)
    sozluk = set(k.emb.w2i)
    onbellek: dict[str, dict[str, set[str]]] = {}

    def synsetler(q):
        if q not in onbellek:
            out = {}
            for w in content_words(strip_politeness(q)):
                kok = stem(w, sozluk)
                ss = set()
                for aday in (w, kok, kok + "mak", kok + "mek"):
                    ss |= lemma.get(aday, set())
                out[kok] = ss
            onbellek[q] = out
        return onbellek[q]

    def ayrik(a, b):
        x, y = synsetler(a), synsetler(b)
        return {w: x[w] for w in x.keys() - y.keys()}, {w: y[w] for w in y.keys() - x.keys()}

    def zit_anlam(a, b):
        xa, yb = ayrik(a, b)
        return float(any(tuple(sorted((s1, s2))) in zit for s in xa.values() for t in yb.values()
                         for s1 in s for s2 in t))

    def es_kapsama(a, b):
        xa, yb = ayrik(a, b)
        if not xa and not yb:
            return 1.0
        sa = set().union(*xa.values()) if xa else set()
        sb = set().union(*yb.values()) if yb else set()
        kapsanan = sum(bool(s & sb) for s in xa.values()) + sum(bool(t & sa) for t in yb.values())
        return kapsanan / (len(xa) + len(yb))

    return [("zit_anlam", zit_anlam), ("es_anlam_kapsama", es_kapsama)]


def kenet_bilgi(k) -> list[str]:
    """KeNet özelliklerinin train ve val çiftlerinde ne sıklıkla devreye girdiği."""
    from essoru.corpus import pairs
    from essoru.paths import PROC
    from essoru.report import fmt, md_table

    f = dict(kenet_ozellikleri(k))
    satir = []
    for bolum in ("train", "val"):
        for y in (0, 1):
            c = [x for x in pairs(PROC, bolum) if int(x["label"]) == y]
            zit = int(sum(f["zit_anlam"](x["q1"], x["q2"]) for x in c))
            kap = [f["es_anlam_kapsama"](x["q1"], x["q2"]) for x in c]
            tam = sum(v == 1.0 for v in kap)
            satir.append([bolum, "aynı" if y else "farklı", len(c), zit, fmt(sum(kap) / len(kap)), tam])
    return ["### KeNet: özelliklerin devreye girme sıklığı", "",
            md_table(["Bölüm", "Etiket", "Çift", "Zıt anlam bulunan", "Ortalama eş anlam kapsama",
                      "Kapsama = 1"], satir), "",
            "Zıt anlam ilişkisi her iki etikette de az ve seyrek bulunuyor; tabloda 'aynı' çiftlerde daha sık. "
            "KeNet ilişkileri kelime düzeyinde olduğu için soru anlamını tek başına belirlemiyor.", ""]


# ---------- kapsam ve kısaltma (#10) ----------

def kapsam_ozellikleri(k) -> list[tuple[str, object]]:
    """Kısa sorunun içerik köklerinin uzun soruda kapsanma oranı ve kısa girdi işareti."""
    sozluk = set(k.emb.w2i)
    onbellek: dict[str, set[str]] = {}

    def kokler(q):
        if q not in onbellek:
            onbellek[q] = {stem(w, sozluk) for w in content_words(strip_politeness(q))}
        return onbellek[q]

    def kapsam(a, b):
        x, y = sorted((kokler(a), kokler(b)), key=len)
        return len(x & y) / len(x) if x else 0.0

    def kisa(a, b):
        return float(min(len(kokler(a)), len(kokler(b))) <= 1 and max(len(kokler(a)), len(kokler(b))) >= 2)

    def oran(a, b):
        x, y = len(kokler(a)), len(kokler(b))
        return min(x, y) / max(x, y) if max(x, y) else 1.0

    return [("kapsam_kisa", kapsam), ("kisa_girdi", kisa), ("icerik_orani", oran)]


# ---------- sayı ve tek kelime ikamesi (#11) ----------

_SAYI_SOZ = {"iki": 2, "üç": 3, "dört": 4, "beş": 5, "altı": 6, "yedi": 7, "sekiz": 8, "dokuz": 9, "on": 10}
_SIRA_SOZ = {"birinci": 1, "ikinci": 2, "üçüncü": 3, "dördüncü": 4, "beşinci": 5, "altıncı": 6,
             "yedinci": 7, "sekizinci": 8, "dokuzuncu": 9, "onuncu": 10}


def sayi_degerleri(q: str) -> set[int]:
    """Rakamla, yazıyla ya da sıra sayısıyla geçen değerler; 'bir' belirsiz olduğu için sayılmaz."""
    import re

    from essoru.text import turkish_lower

    low = turkish_lower(q)
    out = {int(x) for x in re.findall(r"\d+", low)}
    for k in re.findall(r"\w+", low):
        if k in _SAYI_SOZ:
            out.add(_SAYI_SOZ[k])
        sira = next((s for s in _SIRA_SOZ if k.startswith(s)), None)
        if sira:
            out.add(_SIRA_SOZ[sira])
    return out


def sayi_ikame_ozellikleri(k) -> list[tuple[str, object]]:
    """Sayı değeri uyuşmazlığı ve iki soru tek bir içerik kökünde ayrışıyorsa o iki kelimenin benzerliği."""
    sozluk = set(k.emb.w2i)
    onbellek: dict[str, dict[str, str]] = {}

    def kokler(q):
        if q not in onbellek:
            onbellek[q] = {stem(w, sozluk): w for w in content_words(strip_politeness(q))}
        return onbellek[q]

    def sayi(a, b):
        x, y = sayi_degerleri(a), sayi_degerleri(b)
        return float(bool(x or y) and x != y)

    def tek(a, b):
        x, y = kokler(a), kokler(b)
        return float(len(x.keys() - y.keys()) == 1 and len(y.keys() - x.keys()) == 1)

    def kos(a, b):
        x, y = kokler(a), kokler(b)
        if not tek(a, b):
            return 1.0
        u = k.emb.word_vector(x[next(iter(x.keys() - y.keys()))])
        v = k.emb.word_vector(y[next(iter(y.keys() - x.keys()))])
        if u is None or v is None:
            return 0.0
        return float(np.dot(u, v) / max(1e-8, np.linalg.norm(u) * np.linalg.norm(v)))

    return [("sayi_deger_uyusmaz", sayi), ("tek_ikame", tek), ("ikame_kos", kos)]


# ---------- TQP kalıp eşdeğerliği (#13) ----------

def _ayrisan(a: str, b: str) -> tuple[list[str], list[str]]:
    from essoru.text import words

    x, y = words(a), words(b)
    return [w for w in x if w not in y], [w for w in y if w not in x]


def tqp_kaliplari(ciftler, en_az: int = 3, en_uzun: int = 2) -> set[tuple[tuple, tuple]]:
    """Eş anlamlı çiftlerde birlikte değişen 1–2 kelimelik ifadelerden en az 'en_az' kez görülenler (iki yönlü)."""
    from collections import Counter

    say: Counter = Counter()
    for a, b in ciftler:
        x, y = _ayrisan(a, b)
        if 1 <= len(x) <= en_uzun and 1 <= len(y) <= en_uzun:
            say[tuple(sorted((tuple(x), tuple(y))))] += 1
    out = set()
    for (p, q), n in say.items():
        if n >= en_az:
            out |= {(p, q), (q, p)}
    return out


def kalip_kapsama(a: str, b: str, sozluk) -> float:
    """İki sorunun ayrışan kelimelerinden, sözlükteki bir eşdeğerlikle açıklananların oranı."""
    x, y = _ayrisan(a, b)
    if not x and not y:
        return 1.0
    kx, ky = set(), set()
    for p, q in sozluk:
        if set(p) <= set(x) and set(q) <= set(y):
            kx |= set(p)
            ky |= set(q)
    return (sum(w in kx for w in x) + sum(w in ky for w in y)) / (len(x) + len(y))


def tqp_ozellikleri(k) -> list[tuple[str, object]]:
    """TQP'den (val/test ile çakışanlar atılmış) çıkarılan eşdeğerliklerle ayrışan kelimelerin açıklanma oranı."""
    import csv

    from essoru.paths import PROC

    with open(PROC / "tqp_pairs.tsv", encoding="utf-8") as f:
        ciftler = [(r["n1"], r["n2"]) for r in csv.DictReader(f, delimiter="	")]
    sozluk = tqp_kaliplari(ciftler)
    return [("tqp_kalip_kapsama", lambda a, b: kalip_kapsama(a, b, sozluk))]


# Öncelik sırasıyla ekler; her biri Kaynaklar alıp (ad, fonksiyon) listesi döndürür.
EKLER = {"kök bulucu": kok_ozellikleri, "KeNet": kenet_ozellikleri, "kapsam": kapsam_ozellikleri,
         "sayı ve ikame": sayi_ikame_ozellikleri, "TQP kalıp eşdeğerliği": tqp_ozellikleri}
# Artırma ekleri: ad → (artırma kodu, üretici); özellik eklerinden sonra denenir.
ARTIRMA_EKLERI = {"kısaltma artırması": ("kisa", truncation_negatives),
                  "sayı değiştirme artırması": ("sayi", number_change_negatives),
                  "kelime ikamesi artırması": ("ikame", substitution_negatives)}
EK_BILGI = {"kök bulucu": kok_bilgi, "KeNet": kenet_bilgi}
