"""Deney: kelime hizalamalı model val'de tek başına ve son modelle birlikte ölçülür (`reports/hizalama.md`)."""

import time

import numpy as np

from essoru.alignment import DecomposableAttention
from essoru.features import strip_politeness
from essoru.models import Platt
from essoru.paths import REPORTS, SEED
from essoru.pipeline import classifier_step as cs
from essoru.pipeline.common import log, secim_oku, write_report
from essoru.predictor import Kaynaklar, load_predictor
from essoru.report import aralik, fmt, md_table
from essoru.text import words


class Hizalama:
    """Hizalamalı modeli puanlayıcı arayüzüyle sarar (Platt ile kalibre)."""

    tavan = False

    def __init__(self, model, platt, matris, ad):
        self.model, self.platt, self.matris, self.ad = model, platt, matris, ad

    def score(self, ciftler) -> np.ndarray:
        if not ciftler:
            return np.zeros(0)
        z = self.model.predict_logit([(self.matris(a), self.matris(b)) for a, b in ciftler])
        return self.platt.predict(z)


class Ortalama:
    """İki puanlayıcının kalibre puanlarının ortalaması."""

    tavan = False

    def __init__(self, a, b, ad):
        self.a, self.b, self.ad = a, b, ad

    def score(self, ciftler) -> np.ndarray:
        return (self.a.score(ciftler) + self.b.score(ciftler)) / 2


def run(h: int = 64, epochs: int = 30) -> dict:
    sv = secim_oku()["soru_vektoru"]
    k = Kaynaklar(sv)
    v = cs.Veri(k)
    onbellek: dict[str, np.ndarray] = {}

    def matris(q):
        if q not in onbellek:
            satir = []
            for w in words(strip_politeness(q)):
                x = k.emb.word_vector(w)
                if x is not None:
                    x = np.asarray(x, float)
                    satir.append(x / max(1e-8, np.linalg.norm(x)))
            onbellek[q] = np.array(satir) if satir else np.zeros((1, k.emb.p["dim"]))
        return onbellek[q]

    artirma = secim_oku()["siniflandirici"].get("artirma", "oz+tur+ilgisiz+olumsuz")
    egitim = [(matris(a), matris(b), float(y)) for a, b, y in cs.egitim_kumesi(v, artirma)]
    erken = [(matris(a), matris(b), float(y)) for a, b, y in v.es_real]
    t = time.perf_counter()
    m = DecomposableAttention(d=k.emb.p["dim"], h=h, epochs=epochs, seed=SEED).fit(egitim, erken)
    sure = time.perf_counter() - t
    platt = Platt().fit(m.predict_logit([(A, B) for A, B, _ in erken]), np.array([y for _, _, y in erken]))
    hz = Hizalama(m, platt, matris, f"hizalamalı model (h={h})")
    son = load_predictor()
    satirlar = []
    for pu in (hz, son, Ortalama(hz, son, "ortalama (hizalama + son model)")):
        o = cs.degerlendir(v, pu, tam=True)
        satirlar.append((pu.ad, o))
        log(f"hizalama: {pu.ad} acc {o['val_acc']:.3f} AUC {o['auc']:.3f}")
    _rapor(satirlar, m, sure, len(egitim), artirma)
    return {"satirlar": satirlar, "sure": sure}


def _rapor(satirlar, m, sure, n, artirma) -> None:
    s = ["# Deney: kelime hizalamalı model (val)", "",
         "Decomposable attention (Parikh vd., 2016) NumPy ile yazıldı; gradyanlar elle türetildi ve her parametre "
         "sayısal gradyanla denetlendi (`tests/test_alignment.py`). Kelime vektörleri seçilen embedding'den, "
         "sabit. Hizalama ve karşılaştırma tek katmanlı tanh; çıkış [va+vb, va⊙vb, |va−vb|] üzerinde doğrusal, "
         "bu yüzden model simetrik. Eğitim: train fit çiftleri + artırma "
         f"({artirma}), {fmt(n)} çift; erken durma ve Platt yalnızca gerçek ES çiftlerinde.", "",
         f"Eğitim {len(m.gecmis)} dönem sürdü ({fmt(sure, 1)} sn). Bu bir deneydir; ana sisteme alınmadı "
         "(değişiklik 5 yalnızca özellik/artırma eklerini kapsar, ayrı model için önceden yazılmış kural yok).", "",
         md_table(["Yöntem", "Doğruluk", "AUC [%95]", "Kontrollü AUC", "Zor farklı ret", "İlgisiz ret",
                   "Ek farkı en düşük", "Değişmezlik", "Ham tutarlılık aşımı"],
                  [[a, fmt(o["val_acc"]), aralik(o["auc"], o["auc_alt"], o["auc_ust"]), fmt(o["kontrollu_auc"]),
                    fmt(o["zor_farkli"]), fmt(o["ilgisiz_ret"]), fmt(o["ek_min"]), fmt(o["degismezlik"]),
                    fmt(o["tutarlilik_ham"])] for a, o in satirlar]), "",
         "## Örtüşme dilimlerinde AUC", "",
         md_table(["Yöntem", "< 0,10", "0,10–0,20", "0,20–0,35", "≥ 0,35"],
                  [[a] + [f"{fmt(d['auc'])} (n={d['sayi']})" for d in o["dilimler"]] for a, o in satirlar]), "",
         "## Erken durma kaybı", "", "Dönem başına ES kaybı: " + ", ".join(fmt(x) for x in m.gecmis) + "."]
    write_report(REPORTS / "hizalama.md", "\n".join(s))
