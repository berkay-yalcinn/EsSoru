"""Alt parçalı skip-gram + negatif örnekleme (FastText mantığı), NumPy ile elle gradyan."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from essoru.bpe import BPE


def fnv1a(s: str) -> int:
    """32 bit FNV-1a özeti; harf n-gramlarını kovalara dağıtmak için."""
    h = 2166136261
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def char_ngrams(kelime: str, minn: int, maxn: int) -> list[str]:
    """'<kelime>' biçiminin minn..maxn uzunluklu harf n-gramları."""
    w = "<" + kelime + ">"
    return [w[i:i + n] for n in range(minn, maxn + 1) for i in range(len(w) - n + 1)]


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def sgns_batch(W_in, W_out, sub, cnt, hedef, etiket):
    """Bir toplu için skip-gram negatif örnekleme kaybı ve gradyanları.

    h = alt parça satırlarının ortalaması, s = h · u, kayıp = log(1 + exp(-(2y-1) s)).
    Döner: toplam kayıp, her alt parça satırına gidecek gradyan (B, d), çıkış satırı gradyanı (B, K+1, d).
    """
    h = W_in[sub].sum(axis=1) / cnt[:, None]
    U = W_out[hedef]
    s = np.einsum("bd,bkd->bk", h, U)
    isaret = 2.0 * etiket - 1.0
    kayip = float(np.logaddexp(0.0, -isaret * s).sum())
    g = (_sigmoid(s) - etiket).astype(W_in.dtype)
    g_h = np.einsum("bk,bkd->bd", g, U)
    g_U = g[:, :, None] * h[:, None, :]
    return kayip, g_h / cnt[:, None], g_U


class SubwordEmbedding:
    """Kelime vektörü = kelime kimliği, harf n-gramları ve (isteğe bağlı) BPE parçalarının ortalaması."""

    def __init__(self, dim=100, window=4, negatives=10, epochs=8, lr=0.025, subsample=1e-4,
                 min_count=2, minn=3, maxn=5, buckets=100_000, subword="ngram", bpe: BPE | None = None,
                 batch=512, seed=42, tekrar="ortalama"):
        self.p = dict(dim=dim, window=window, negatives=negatives, epochs=epochs, lr=lr, subsample=subsample,
                      min_count=min_count, minn=minn, maxn=maxn, buckets=buckets, subword=subword,
                      batch=batch, seed=seed, tekrar=tekrar)
        self.bpe = bpe
        self.words: list[str] = []
        self.w2i: dict[str, int] = {}
        self.counts = np.zeros(0, dtype=np.int64)
        self.W_in = None
        self.W_out = None
        self._norm = None

    # ---------- alt parçalar ----------
    def _boyutlar(self):
        V = len(self.words)
        B = self.p["buckets"] if "ngram" in self.p["subword"] else 0
        P = len(self.bpe.vocab) if (self.bpe is not None and "bpe" in self.p["subword"]) else 0
        return V, B, P

    def subword_ids(self, kelime: str) -> list[int]:
        """Kelimenin giriş matrisindeki satırları."""
        if not kelime:
            return []
        V, B, P = self._boyutlar()
        ids = []
        if kelime in self.w2i:
            ids.append(self.w2i[kelime])
        if B:
            ids.extend(V + fnv1a(g) % B for g in char_ngrams(kelime, self.p["minn"], self.p["maxn"]))
        if P:
            for parca in self.bpe.encode_word(kelime):
                j = self.bpe.vocab.get(parca)
                if j is not None:
                    ids.append(V + B + j)
        return ids

    def subword_names(self, kelime: str) -> list[str]:
        """Demo için kelimenin alt parça adları."""
        ad = []
        if "ngram" in self.p["subword"]:
            ad += char_ngrams(kelime, self.p["minn"], self.p["maxn"])
        if self.bpe is not None and "bpe" in self.p["subword"]:
            ad += self.bpe.encode_word(kelime)
        return ad

    # ---------- eğitim ----------
    def fit(self, cumleler: list[list[str]], kayit=None) -> list[float]:
        """Cümle listesi (kelime listeleri) üzerinde eğitir; dönem başına ortalama kaybı döndürür."""
        p = self.p
        rng = np.random.default_rng(p["seed"])
        say = Counter(w for c in cumleler for w in c)
        self.words = sorted((w for w, n in say.items() if n >= p["min_count"]), key=lambda w: (-say[w], w))
        self.w2i = {w: i for i, w in enumerate(self.words)}
        self.counts = np.array([say[w] for w in self.words], dtype=np.int64)
        V, B, P = self._boyutlar()
        d = p["dim"]
        pad = V + B + P
        self.W_in = ((rng.random((pad + 1, d)) - 0.5) / d).astype(np.float32)
        self.W_in[pad] = 0.0
        self.W_out = np.zeros((V, d), dtype=np.float32)

        alt = [self.subword_ids(w) for w in self.words]
        L = max(len(a) for a in alt)
        SUB = np.full((V, L), pad, dtype=np.int64)
        for i, a in enumerate(alt):
            SUB[i, :len(a)] = a
        CNT = np.array([len(a) for a in alt], dtype=np.float32)

        akis, cid = [], []
        for k, c in enumerate(cumleler):
            ids = [self.w2i[w] for w in c if w in self.w2i]
            akis.extend(ids)
            cid.extend([k] * len(ids))
        akis = np.array(akis, dtype=np.int64)
        cid = np.array(cid, dtype=np.int64)
        toplam = self.counts.sum()

        olas = self.counts.astype(np.float64) ** 0.75
        olas /= olas.sum()
        tablo = np.searchsorted(np.cumsum(olas), (np.arange(1_000_000) + 0.5) / 1_000_000)
        tablo = np.minimum(tablo, V - 1)

        K = p["negatives"]
        etiket = np.zeros((p["batch"], K + 1), dtype=np.float32)
        etiket[:, 0] = 1.0
        # Toplam adım sayısı öğrenme oranını doğrusal azaltmak için önceden kestirilir.
        tahmini = None
        adim = 0
        gecmis = []
        for ep in range(p["epochs"]):
            if p["subsample"] > 0:
                f = self.counts[akis] / toplam
                tut = np.minimum(1.0, np.sqrt(p["subsample"] / f) + p["subsample"] / f)
                m = rng.random(len(akis)) < tut
                a, ci = akis[m], cid[m]
            else:
                a, ci = akis, cid
            b = rng.integers(1, p["window"] + 1, len(a))
            merk, bag = [], []
            for o in range(1, p["window"] + 1):
                ayni = ci[:-o] == ci[o:]
                i = np.nonzero(ayni & (o <= b[:-o]))[0]
                merk.append(a[i]); bag.append(a[i + o])
                j = np.nonzero(ayni & (o <= b[o:]))[0]
                merk.append(a[j + o]); bag.append(a[j])
            merk = np.concatenate(merk)
            bag = np.concatenate(bag)
            sira = rng.permutation(len(merk))
            merk, bag = merk[sira], bag[sira]
            if tahmini is None:
                tahmini = max(1, p["epochs"] * int(np.ceil(len(merk) / p["batch"])))
            top_kayip = 0.0
            for s in range(0, len(merk), p["batch"]):
                c = merk[s:s + p["batch"]]
                n = len(c)
                lr = p["lr"] * max(1e-4, 1.0 - adim / tahmini)
                negs = tablo[rng.integers(0, len(tablo), (n, K))]
                hedef = np.concatenate([bag[s:s + n, None], negs], axis=1)
                cnt = CNT[c]
                Lb = int(cnt.max())
                sub = SUB[c, :Lb]
                kayip, g_sub, g_U = sgns_batch(self.W_in, self.W_out, sub, cnt, hedef, etiket[:n])
                ho, hi = hedef.ravel(), sub.ravel()
                go = g_U.reshape(-1, d) * self._olcek(ho, V)[:, None]
                gi = np.repeat(g_sub, Lb, axis=0) * self._olcek(hi, pad + 1)[:, None]
                np.add.at(self.W_out, ho, (-lr) * go)
                np.add.at(self.W_in, hi, (-lr) * gi)
                self.W_in[pad] = 0.0
                top_kayip += kayip
                adim += 1
            gecmis.append(top_kayip / max(1, len(merk)))
            if kayit:
                kayit(f"dönem {ep + 1}: kayıp {gecmis[-1]:.4f}, çift {len(merk)}")
        self._norm = None
        return gecmis

    def _olcek(self, idx: np.ndarray, n: int) -> np.ndarray:
        """Aynı satır bir toplu içinde k kez geçerse gradyanı k (ya da √k) ile bölünür; sık satırların şişmesini önler."""
        if self.p["tekrar"] == "toplam":
            return np.ones(len(idx), dtype=np.float32)
        k = np.bincount(idx, minlength=n)[idx].astype(np.float32)
        return 1.0 / k if self.p["tekrar"] == "ortalama" else 1.0 / np.sqrt(k)

    # ---------- kullanım ----------
    def word_vector(self, kelime: str):
        """Kelimenin vektörü; hiç alt parçası yoksa None."""
        ids = self.subword_ids(kelime)
        if not ids:
            return None
        return self.W_in[ids].mean(axis=0)

    def vocab_matrix(self) -> np.ndarray:
        """Sözlükteki kelimelerin birim uzunluklu vektörleri."""
        if self._norm is None:
            M = np.stack([self.word_vector(w) for w in self.words]).astype(np.float32)
            self._norm = M / np.maximum(1e-8, np.linalg.norm(M, axis=1, keepdims=True))
        return self._norm

    def most_similar(self, kelime: str, k: int = 10) -> list[tuple[str, float]]:
        v = self.word_vector(kelime)
        if v is None:
            return []
        v = v / max(1e-8, float(np.linalg.norm(v)))
        cos = self.vocab_matrix() @ v
        sira = np.argsort(-cos)
        out = []
        for i in sira:
            if self.words[i] != kelime:
                out.append((self.words[i], float(cos[i])))
            if len(out) == k:
                break
        return out

    def save(self, yol: Path) -> None:
        yol = Path(yol)
        meta = {"p": self.p, "words": self.words,
                "bpe": None if self.bpe is None else {"merges": [list(m) for m in self.bpe.merges],
                                                      "taban": self.bpe._taban}}
        np.savez(yol.with_suffix(".npz"), W_in=self.W_in, W_out=self.W_out, counts=self.counts,
                 meta=np.array(json.dumps(meta, ensure_ascii=False)))

    @classmethod
    def load(cls, yol: Path) -> "SubwordEmbedding":
        z = np.load(Path(yol).with_suffix(".npz"))
        meta = json.loads(str(z["meta"]))
        bpe = None
        if meta["bpe"] is not None:
            bpe = BPE()
            bpe.merges = [tuple(m) for m in meta["bpe"]["merges"]]
            bpe._sozlugu_kur(meta["bpe"]["taban"])
        m = cls(bpe=bpe, **meta["p"])
        m.words = meta["words"]
        m.w2i = {w: i for i, w in enumerate(m.words)}
        m.counts = z["counts"]
        m.W_in = z["W_in"]
        m.W_out = z["W_out"]
        return m
