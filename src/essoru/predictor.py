"""Eğitilmiş çift sınıflandırıcıyı kaynaklarıyla birlikte kurar ve puanlar."""

import pickle
import random

import numpy as np

from essoru.bpe import BPE
from essoru.corpus import pairs, turkqp_questions
from essoru.embedding import SubwordEmbedding
from essoru.extras import EKLER, EkOzellik
from essoru.features import PairFeaturizer
from essoru.models import MLP, LogisticRegression, Platt, Standardizer
from essoru.paths import ART, PROC
from essoru.sentvec import SentenceEncoder
from essoru.text import words
from essoru.tfidf import TfIdf

ES_ORANI = 0.15


def split_fit_es(train_ciftleri: list[dict], seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Train gruplarının ~%15'ini erken durma ve Platt için ayırır (grup bütün kalır)."""
    gruplar = sorted({c["grup"] for c in train_ciftleri})
    random.Random(seed).shuffle(gruplar)
    boyut = {}
    for c in train_ciftleri:
        boyut[c["grup"]] = boyut.get(c["grup"], 0) + 1
    hedef = ES_ORANI * len(train_ciftleri)
    es, n = set(), 0
    for g in gruplar:
        if n >= hedef:
            break
        if n + boyut[g] <= hedef * 1.6:
            es.add(g)
            n += boyut[g]
    return [c for c in train_ciftleri if c["grup"] not in es], [c for c in train_ciftleri if c["grup"] in es]


class Kaynaklar:
    """Seçilmiş embedding, BPE, TF-IDF ve soru vektörü kodlayıcısı."""

    def __init__(self, sv_mod: str, seed: int = 42):
        self.emb = SubwordEmbedding.load(ART / "embedding.npz")
        self.bpe = BPE.load(ART / "bpe.json")
        self.train_q = turkqp_questions(PROC, "train")
        self.tf_kelime = TfIdf(words).fit(self.train_q)
        self.tf_bpe = TfIdf(self.bpe.encode).fit(self.train_q)
        self.sv_mod = sv_mod
        self.encoder = SentenceEncoder(self.emb, sv_mod, tfidf=self.tf_kelime).fit(self.train_q)
        self.train = pairs(PROC, "train")
        self.fit, self.es = split_fit_es(self.train, seed=seed)

    def featurizer(self, tur_egilim: dict, vektor: bool) -> PairFeaturizer:
        return PairFeaturizer(self.emb, self.encoder, self.tf_kelime, self.tf_bpe, tur_egilim, vektor=vektor)


class Puanlayici:
    """Özellik → ölçekleme → model(ler) → Platt; VE birleşiminde kalibre puanların en düşüğü.

    tavan=True ise bir çiftin puanı, iki sorunun kendisiyle aldığı puanları geçemez.
    """

    def __init__(self, featurizer, std: Standardizer, modeller: list, plattlar: list[Platt], sutun=None,
                 ad: str = "", tavan: bool = True):
        self.f, self.std, self.modeller, self.plattlar = featurizer, std, modeller, plattlar
        self.sutun = sutun
        self.ad = ad
        self.esik = 0.5
        self.tavan = tavan
        self._kendi: dict[str, float] = {}

    def _X(self, ciftler):
        X = self.f.matrix(ciftler)
        if self.sutun is not None:
            X = X[:, self.sutun]
        return self.std.transform(X)

    def logits(self, ciftler) -> list[np.ndarray]:
        X = self._X(ciftler)
        return [m.predict_logit(X) for m in self.modeller]

    def raw_score(self, ciftler) -> np.ndarray:
        """Tavan uygulanmamış model puanı."""
        if not ciftler:
            return np.zeros(0)
        p = [pl.predict(z) for pl, z in zip(self.plattlar, self.logits(ciftler))]
        return np.min(np.stack(p), axis=0)

    def self_score(self, sorular) -> np.ndarray:
        """Her sorunun kendisiyle aldığı ham puan (önbellekli)."""
        yeni = sorted({q for q in sorular if q not in self._kendi})
        if yeni:
            for q, p in zip(yeni, self.raw_score([(q, q) for q in yeni])):
                self._kendi[q] = float(p)
        return np.array([self._kendi[q] for q in sorular])

    def score(self, ciftler) -> np.ndarray:
        p = self.raw_score(ciftler)
        if not self.tavan or not len(p):
            return p
        a = self.self_score([c[0] for c in ciftler])
        b = self.self_score([c[1] for c in ciftler])
        return np.minimum(p, np.minimum(a, b))

    # ---------- kayıt ----------
    def durum(self) -> dict:
        def m_durum(m):
            return {"sinif": type(m).__name__, "hp": {k: getattr(m, k) for k in ("l2", "lr", "epochs", "batch",
                                                                                "patience", "seed")}
                    | ({"hidden": m.hidden} if isinstance(m, MLP) else {}),
                    "param": {k: np.array(getattr(m, k)) for k in m.PARAM}}
        return {"ad": self.ad, "esik": self.esik, "std": (self.std.mu, self.std.sd), "sutun": self.sutun,
                "modeller": [m_durum(m) for m in self.modeller], "platt": [(p.a, p.b) for p in self.plattlar],
                "tavan": self.tavan, "vektor": self.f.vektor, "tur_egilim": self.f.tur_egilim, "isimler": self.f.names}

    def save(self, yol, ek: dict) -> None:
        with open(yol, "wb") as f:
            pickle.dump({"puanlayici": self.durum(), **ek}, f)


def load_predictor(yol=None) -> "Puanlayici":
    """Kaydedilmiş puanlayıcıyı kaynaklarıyla yeniden kurar."""
    with open(yol or ART / "model.pkl", "rb") as f:
        d = pickle.load(f)
    p = d["puanlayici"]
    k = Kaynaklar(d["sv_mod"])
    feat = k.featurizer(p["tur_egilim"], p["vektor"])
    for ad in d.get("ekler", []):
        feat = EkOzellik(feat, EKLER[ad](k))
    modeller = []
    for m in p["modeller"]:
        cls = MLP if m["sinif"] == "MLP" else LogisticRegression
        obj = cls(**m["hp"])
        for ad, v in m["param"].items():
            setattr(obj, ad, v if v.ndim else float(v))
        modeller.append(obj)
    std = Standardizer()
    std.mu, std.sd = p["std"]
    plattlar = []
    for a, b in p["platt"]:
        pl = Platt()
        pl.a, pl.b = a, b
        plattlar.append(pl)
    pu = Puanlayici(feat, std, modeller, plattlar, sutun=p["sutun"], ad=p["ad"], tavan=p.get("tavan", True))
    pu.esik = p["esik"]
    pu.kaynak = k
    pu.meta = d
    return pu
