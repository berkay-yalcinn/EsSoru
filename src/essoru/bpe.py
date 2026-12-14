"""Sıfırdan BPE tokenizer: eğitim, kodlama, çözme, kaydetme ve yükleme."""

import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

from essoru.text import words

EOW = "</w>"
OZEL = ["<pad>", "<unk>"]


def _semboller(kelime: str) -> list[str]:
    """Kelimeyi harflere böler; son harfe kelime sonu işareti eklenir."""
    s = list(kelime)
    s[-1] = s[-1] + EOW
    return s


def _birlestir(semboller: list[str], a: str, b: str) -> list[str]:
    """Bitişik (a, b) çiftlerini soldan sağa tek sembole indirir."""
    cikti = []
    i = 0
    while i < len(semboller):
        if i + 1 < len(semboller) and semboller[i] == a and semboller[i + 1] == b:
            cikti.append(a + b)
            i += 2
        else:
            cikti.append(semboller[i])
            i += 1
    return cikti


def _ciftler(semboller: list[str]) -> Counter:
    return Counter(zip(semboller, semboller[1:]))


class BPE:
    """Kelime sonu işaretli bayt çifti kodlaması."""

    def __init__(self):
        self.merges: list[tuple[str, str]] = []
        self.ranks: dict[tuple[str, str], int] = {}
        self.vocab: dict[str, int] = {}
        self._onbellek: dict[str, list[str]] = {}

    # ---------- eğitim ----------
    def train(self, kelime_frekans: dict[str, int], vocab_size: int, min_char_freq: int = 1) -> "BPE":
        """Sözlük boyutuna ulaşana kadar en sık bitişik çifti birleştirir.

        Frekansı min_char_freq altındaki harfler alfabeye girmez; bu harfleri içeren kelimeler eğitime alınmaz.
        """
        harf = Counter()
        for k, n in kelime_frekans.items():
            for ch in k:
                harf[ch] += n
        nadir = {ch for ch, n in harf.items() if n < min_char_freq}
        anahtarlar = sorted(k for k in kelime_frekans if k and not (set(k) & nadir))
        sozcukler = [_semboller(k) for k in anahtarlar]
        frek = [kelime_frekans[k] for k in anahtarlar]
        taban = sorted({s for sz in sozcukler for s in sz})
        cift_say: Counter = Counter()
        nerede: dict[tuple[str, str], set[int]] = defaultdict(set)
        for i, sz in enumerate(sozcukler):
            for c, n in _ciftler(sz).items():
                cift_say[c] += n * frek[i]
                nerede[c].add(i)
        yigin = [(-n, c) for c, n in cift_say.items()]
        heapq.heapify(yigin)
        birlesme_sayisi = max(0, vocab_size - len(OZEL) - len(taban))
        self.merges = []
        while len(self.merges) < birlesme_sayisi and yigin:
            neg, c = heapq.heappop(yigin)
            # Yığında bayat kalan kayıt atlanır.
            if cift_say.get(c, 0) != -neg or -neg <= 0:
                continue
            a, b = c
            self.merges.append(c)
            degisen = defaultdict(int)
            for i in list(nerede[c]):
                eski = sozcukler[i]
                if len(eski) < 2:
                    continue
                yeni = _birlestir(eski, a, b)
                if len(yeni) == len(eski):
                    continue
                for p, n in _ciftler(eski).items():
                    degisen[p] -= n * frek[i]
                for p, n in _ciftler(yeni).items():
                    degisen[p] += n * frek[i]
                    nerede[p].add(i)
                sozcukler[i] = yeni
            for p, d in degisen.items():
                if d == 0:
                    continue
                cift_say[p] += d
                if cift_say[p] > 0:
                    heapq.heappush(yigin, (-cift_say[p], p))
            del cift_say[c]
            nerede.pop(c, None)
        self._sozlugu_kur(taban)
        return self

    def _sozlugu_kur(self, taban: list[str]) -> None:
        self.ranks = {c: i for i, c in enumerate(self.merges)}
        sira = OZEL + taban + [a + b for a, b in self.merges]
        self.vocab = {}
        for s in sira:
            if s not in self.vocab:
                self.vocab[s] = len(self.vocab)
        self._taban = taban
        self._onbellek = {}

    # ---------- kodlama ----------
    def encode_word(self, kelime: str) -> list[str]:
        """Tek kelimeyi birleştirme sırasına göre parçalara ayırır."""
        if kelime in self._onbellek:
            return self._onbellek[kelime]
        s = _semboller(kelime)
        while len(s) > 1:
            en_iyi = None
            en_sira = None
            for c in zip(s, s[1:]):
                r = self.ranks.get(c)
                if r is not None and (en_sira is None or r < en_sira):
                    en_iyi, en_sira = c, r
            if en_iyi is None:
                break
            s = _birlestir(s, *en_iyi)
        self._onbellek[kelime] = s
        return s

    def merge_steps(self, kelime: str) -> list[list[str]]:
        """Harflerden son parçalara her birleştirme adımındaki parça listesi; demoda gösterilir."""
        s = _semboller(kelime)
        adimlar = [s]
        while len(s) > 1:
            en_iyi = min((c for c in zip(s, s[1:]) if c in self.ranks), key=self.ranks.get, default=None)
            if en_iyi is None:
                break
            s = _birlestir(s, *en_iyi)
            adimlar.append(s)
        return adimlar

    def encode(self, metin: str) -> list[str]:
        """Metni temizler ve parça listesine çevirir."""
        cikti = []
        for k in words(metin):
            cikti.extend(self.encode_word(k))
        return cikti

    def encode_ids(self, metin: str) -> list[int]:
        unk = self.vocab["<unk>"]
        return [self.vocab.get(p, unk) for p in self.encode(metin)]

    def decode(self, parcalar: list[str]) -> str:
        """Parçaları kelime sonu işaretinden boşluk koyarak birleştirir."""
        return "".join(parcalar).replace(EOW, " ").strip()

    def decode_ids(self, ids: list[int]) -> str:
        ters = {i: p for p, i in self.vocab.items()}
        return self.decode([ters[i] for i in ids])

    # ---------- kayıt ----------
    def save(self, yol: Path) -> None:
        veri = {"merges": [list(c) for c in self.merges], "taban": self._taban}
        Path(yol).write_text(json.dumps(veri, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, yol: Path) -> "BPE":
        veri = json.loads(Path(yol).read_text(encoding="utf-8"))
        b = cls()
        b.merges = [tuple(c) for c in veri["merges"]]
        b._sozlugu_kur(veri["taban"])
        return b


def word_frequencies(cumleler) -> Counter:
    """Cümle listesinden temizlenmiş kelime frekansı çıkarır."""
    say = Counter()
    for c in cumleler:
        say.update(words(c))
    return say
