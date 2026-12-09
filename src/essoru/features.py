"""Çift özellikleri: benzerlikler, soru türü ve fark özellikleri."""

import math
import re
from collections import defaultdict

import numpy as np

from essoru.qtype import question_type, question_types
from essoru.text import words

# Selamlama ve nezaket ifadeleri; baştan, sondan ve "acaba/lütfen" her yerden silinir.
_BAS = [("merhaba",), ("merhabalar",), ("iyi", "günler"), ("iyi", "akşamlar"), ("günaydın",), ("selam",),
        ("selamlar",), ("hocam",), ("sayın", "yetkili"), ("kolay", "gelsin")]
_SON = [("teşekkürler",), ("teşekkür", "ederim"), ("teşekkür", "ederiz"), ("şimdiden", "teşekkürler"),
        ("saygılarımla",), ("iyi", "günler"), ("iyi", "çalışmalar"), ("hocam",)]
_HER_YER = {"acaba", "lütfen", "rica", "ediyorum"}

# İçerik dışı sayılan dolgu, soru ve bağlaç kelimeleri.
DOLGU = {
    "var", "yok", "bir", "ve", "veya", "ya", "ile", "için", "de", "da", "ki", "bu", "şu", "o", "ben", "biz",
    "sen", "siz", "benim", "bizim", "beni", "bana", "bize", "ne", "neler", "nedir", "nelerdir", "neyi", "neye",
    "nasıl", "nerede", "nereden", "nereye", "neresi", "nerededir", "kim", "kime", "kimler", "kimlere", "kimin",
    "kimdir", "hangi", "hangisi", "hangileri", "kaç", "kaçta", "zaman", "neden", "niçin", "niye", "kadar",
    "şekilde", "olarak", "gibi", "daha", "en", "çok", "her", "hiç", "şey", "istiyorum", "isterim",
    "olur", "olabilir", "oluyor", "gerekir", "gerekiyor", "gerekli", "gereken", "mümkün", "hakkında", "bilgi",
    "almak", "misiniz", "musunuz", "mısınız", "ise", "eğer", "olan", "midir", "mıdır", "mudur", "müdür",
    "acaba", "lütfen", "merhaba", "teşekkürler", "hocam", "üniversite", "üniversitesi", "üniversitenizde",
    "üniversitede", "okul", "bilginin", "istanbul",
}
_MI = re.compile(r"^m[ıiuü](y[ıiuü]m|y[ıiuü]z|s[ıiuü]n|s[ıiuü]n[ıiuü]z|d[ıiuü]r)?$")
_SAYI = re.compile(r"^\d+([.,]\d+)?\.?$")
# Fiil olumsuzluğu: -mIyor, -mAyAcAk, -mAdI, -mAmIş, -mAz; kelimenin en az ikinci harfinden sonra.
_OLUMSUZ = re.compile(r"^.{2,}(m[ıiuü]yor|m[ae]y[ae]c[ae]k|m[ae]d[ıiuü]|m[ae]m[ıiuü]ş|m[ae]z(l[ae]r)?|m[ae]m[ae]l[ıi]|[ae]m[ae]z)")
_OLUMSUZ_ISTISNA = {"mezun", "kazanmaz", "namaz", "imkansız"}


def _bas_sil(w: list[str]) -> list[str]:
    degisti = True
    while degisti and w:
        degisti = False
        for k in _BAS:
            if tuple(w[:len(k)]) == k:
                w = w[len(k):]
                degisti = True
    degisti = True
    while degisti and w:
        degisti = False
        for k in _SON:
            if len(w) >= len(k) and tuple(w[-len(k):]) == k:
                w = w[:-len(k)]
                degisti = True
    return w


def strip_politeness(metin: str) -> str:
    """Selamlama ve nezaket kelimelerini siler, temizlenmiş metni döndürür."""
    w = [k for k in words(metin) if k not in _HER_YER]
    return " ".join(_bas_sil(w))


def content_words(metin: str) -> set[str]:
    """Soru kalıpları, ekler, dolgu ve sayılar çıkarılmış içerik kelimeleri."""
    return {k for k in strip_politeness(metin).split()
            if k not in DOLGU and not _MI.match(k) and not _SAYI.match(k) and len(k) > 1}


def numbers(metin: str) -> set[str]:
    return {k.rstrip(".") for k in words(metin) if _SAYI.match(k)}


def has_negation(metin: str) -> bool:
    for k in words(metin):
        if k in ("değil", "değilim", "değiliz", "değilse", "hayır"):
            return True
        if k not in _OLUMSUZ_ISTISNA and _OLUMSUZ.match(k):
            return True
    return False


def type_pair_tendency(ciftler) -> dict:
    """Train çiftlerinden (tür1, tür2) için merkezlenmiş, düzleştirilmiş log-olasılık oranı."""
    say = defaultdict(lambda: [0, 0])
    P = N = 0
    for a, b, y in ciftler:
        k = tuple(sorted((question_type(a), question_type(b))))
        say[k][int(y)] += 1
        P += int(y)
        N += 1 - int(y)
    taban = math.log((P + 1) / (N + 1))
    return {k: math.log((v[1] + 1) / (v[0] + 1)) - taban for k, v in say.items()}


def _harf3(s: str) -> set[str]:
    s = f" {s} "
    return {s[i:i + 3] for i in range(len(s) - 2)}


def _jac(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


class PairFeaturizer:
    """İki sorudan sabit uzunlukta özellik vektörü üretir; soru başına hesaplar önbelleğe alınır."""

    TEMEL = ["sv_kos", "tfidf_kelime", "tfidf_bpe", "jaccard", "icerik_jaccard", "harf3_jaccard",
             "uzunluk_fark", "tur_ayni", "tur_cakisma", "tur_egilim", "fark_payi", "fark_hiza_ort",
             "fark_hiza_min", "sayi_uyusmaz", "olumsuz_uyusmaz", "tek_tarafli", "icerik_bos"]

    def __init__(self, emb, encoder, tf_kelime, tf_bpe, tur_egilim: dict, vektor: bool = False):
        self.emb, self.encoder = emb, encoder
        self.tf_kelime, self.tf_bpe = tf_kelime, tf_bpe
        self.tur_egilim = tur_egilim
        self.vektor = vektor
        self._q: dict[str, dict] = {}
        self._satir: dict[tuple[str, str], np.ndarray] = {}
        self.names = list(self.TEMEL)
        if vektor:
            d = emb.W_in.shape[1]
            self.names += [f"fark_{i}" for i in range(d)] + [f"carpim_{i}" for i in range(d)]

    def _soru(self, metin: str) -> dict:
        if metin in self._q:
            return self._q[metin]
        t = strip_politeness(metin)
        v = np.asarray(self.encoder.encode(t), dtype=float)
        nv = np.linalg.norm(v)
        icerik = content_words(t)
        kv = {}
        for k in icerik:
            x = self.emb.word_vector(k)
            if x is not None:
                x = np.asarray(x, float)
                kv[k] = x / max(1e-8, np.linalg.norm(x))
        bilgi = {"t": t, "w": set(t.split()), "n": len(t.split()), "v": v / nv if nv > 0 else v,
                 "tf_k": self.tf_kelime.transform(t), "tf_b": self.tf_bpe.transform(t),
                 "tur": question_type(t), "turler": question_types(t), "icerik": icerik, "kv": kv,
                 "harf3": _harf3(t), "sayi": numbers(t), "olumsuz": has_negation(t)}
        self._q[metin] = bilgi
        return bilgi

    def _hiza(self, a: dict, b: dict) -> list[float]:
        """Ortak olmayan içerik kelimelerinin diğer sorudaki en yakın içerik kelimesine kosinüsü."""
        out = []
        for x, y in ((a, b), (b, a)):
            for k in sorted(x["icerik"] - y["icerik"]):
                if k not in x["kv"] or not y["kv"]:
                    out.append(0.0)
                    continue
                out.append(max(float(x["kv"][k] @ v) for v in y["kv"].values()))
        return out

    def features(self, q1: str, q2: str) -> np.ndarray:
        anahtar = (q1, q2)
        if anahtar not in self._satir:
            self._satir[anahtar] = self._hesapla(q1, q2)
        return self._satir[anahtar]

    def _hesapla(self, q1: str, q2: str) -> np.ndarray:
        a, b = self._soru(q1), self._soru(q2)
        hiza = self._hiza(a, b)
        fa, fb = a["icerik"] - b["icerik"], b["icerik"] - a["icerik"]
        birlesim = a["icerik"] | b["icerik"]
        cakisma = float(bool(a["turler"]) and bool(b["turler"]) and not (a["turler"] & b["turler"]))
        egilim = self.tur_egilim.get(tuple(sorted((a["tur"], b["tur"]))), 0.0)
        f = [
            float(a["v"] @ b["v"]),
            self.tf_kelime.dot(a["tf_k"], b["tf_k"]),
            self.tf_bpe.dot(a["tf_b"], b["tf_b"]),
            _jac(a["w"], b["w"]),
            _jac(a["icerik"], b["icerik"]),
            _jac(a["harf3"], b["harf3"]),
            abs(math.log((a["n"] + 1) / (b["n"] + 1))),
            float(a["tur"] == b["tur"]),
            cakisma,
            egilim,
            (len(fa) + len(fb)) / len(birlesim) if birlesim else 0.0,
            float(np.mean(hiza)) if hiza else 1.0,
            float(np.min(hiza)) if hiza else 1.0,
            float(a["sayi"] != b["sayi"]),
            float(a["olumsuz"] != b["olumsuz"]),
            float(bool(fa) != bool(fb)),
            float(not a["icerik"] or not b["icerik"]),
        ]
        if self.vektor:
            f += list(np.abs(a["v"] - b["v"])) + list(a["v"] * b["v"])
        return np.asarray(f, dtype=float)

    def matrix(self, ciftler) -> np.ndarray:
        return np.stack([self.features(a, b) for a, b in ciftler]) if ciftler else np.zeros((0, len(self.names)))
