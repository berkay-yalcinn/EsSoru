"""Sınıflandırıcı adımı: aday ızgarası, kabul sınırları, val ile seçim ve kayıt."""

import json

import numpy as np

from essoru.augment import negation_negatives, self_pairs, type_swap_negatives, unrelated_negatives
from essoru.corpus import pairs, read_tsv
from essoru.evaluation import (
    best_threshold, consistency_excess, diag_accuracy, hard_masks, invariance, rate, threshold_metrics,
)
from essoru.features import type_pair_tendency
from essoru.metrics import bootstrap_ci, controlled_auc, reliability_bins, roc_auc
from essoru.models import MLP, LogisticRegression, Platt, Standardizer
from essoru.paths import ART, DIAG, PROC, SEED
from essoru.pipeline.common import ORTUSME_SINIRLARI, log, secim_oku, secim_yaz
from essoru.predictor import Kaynaklar, Puanlayici

AUG_N = 500
ILGISIZ_N = 300
SINIRLAR = {"val_acc": 0.78, "ilgisiz_ret": 0.90, "ek_min": 0.85, "degismezlik": 0.95, "tutarlilik": 0.10}
ARTIRMALAR = ("yok", "oz+tur", "oz+tur+ilgisiz", "oz+tur+ilgisiz+olumsuz")
OZELLIKLER = ("temel", "temel+vektor")
MLP_AYARLARI = [{"hidden": 16, "l2": 1e-3}, {"hidden": 16, "l2": 1e-2}, {"hidden": 64, "l2": 1e-3},
                {"hidden": 64, "l2": 1e-2}]


class Veri:
    """Bütün adayların paylaştığı çift kümeleri."""

    def __init__(self, k: Kaynaklar, ek_artirma: dict | None = None, seed: int = SEED):
        self.k = k
        self.seed = seed
        fit_q = sorted({c["q1"] for c in k.fit} | {c["q2"] for c in k.fit})
        self.fit_q = fit_q
        self.fit_real = [(c["q1"], c["q2"], c["label"]) for c in k.fit]
        self.es_real = [(c["q1"], c["q2"], c["label"]) for c in k.es]
        self.artirma = {
            "oz": self_pairs(fit_q, AUG_N, seed),
            "tur": type_swap_negatives(fit_q, AUG_N, seed),
            "ilgisiz": unrelated_negatives(fit_q, k.fit, AUG_N, seed),
            "olumsuz": negation_negatives(fit_q, AUG_N, seed),
        }
        if ek_artirma:
            self.artirma.update(ek_artirma)
        self.tur_egilim = type_pair_tendency(self.fit_real)
        self.val = pairs(PROC, "val")
        self.val_xy = [(c["q1"], c["q2"]) for c in self.val]
        self.y_val = np.array([c["label"] for c in self.val])
        val_q = sorted({c["q1"] for c in self.val} | {c["q2"] for c in self.val})
        self.ilgisiz_val = [(a, b) for a, b, _ in unrelated_negatives(val_q, self.val, ILGISIZ_N, SEED)]
        self.maske = hard_masks(self.val)
        self.ek = read_tsv(DIAG / "ek_farki.tsv")
        self.featurizer = {"temel": k.featurizer(self.tur_egilim, False),
                           "temel+vektor": k.featurizer(self.tur_egilim, True)}


def egitim_kumesi(v: Veri, artirma: str) -> list[tuple[str, str, int]]:
    parca = artirma.split("+") if artirma != "yok" else []
    out = list(v.fit_real)
    for p in parca:
        out += v.artirma[p]
    return out


def egit(v: Veri, ozellik: str, artirma: str, model_tanim: list[dict], sutun=None, ad="",
         seed: int | None = None) -> Puanlayici:
    """Modelleri train_fit (+artırma) ile eğitir, erken durma ve Platt'ı yalnızca gerçek ES çiftlerinde yapar."""
    f = v.featurizer[ozellik]
    tr = egitim_kumesi(v, artirma)
    X = f.matrix([(a, b) for a, b, _ in tr])
    y = np.array([t for _, _, t in tr], dtype=float)
    Xe = f.matrix([(a, b) for a, b, _ in v.es_real])
    ye = np.array([t for _, _, t in v.es_real], dtype=float)
    if sutun is not None:
        X, Xe = X[:, sutun], Xe[:, sutun]
    std = Standardizer().fit(X)
    X, Xe = std.transform(X), std.transform(Xe)
    modeller, plattlar = [], []
    for t in model_tanim:
        if t["tur"] == "LR":
            m = LogisticRegression(l2=t.get("l2", 1e-3), lr=0.01, epochs=300, patience=20,
                                   seed=v.seed if seed is None else seed)
        else:
            m = MLP(hidden=t["hidden"], l2=t["l2"], lr=0.005, epochs=300, patience=20,
                    seed=v.seed if seed is None else seed)
        m.fit(X, y, Xe, ye)
        modeller.append(m)
        plattlar.append(Platt().fit(m.predict_logit(Xe), ye))
    return Puanlayici(f, std, modeller, plattlar, sutun=sutun, ad=ad)


def degerlendir(v: Veri, pu: Puanlayici, tam: bool = False) -> dict:
    """Seçim ölçüleri; tam=True ise rapor için ek ayrıntılar."""
    p = pu.score(v.val_xy)
    esik = best_threshold(v.y_val, p)
    pu.esik = esik
    tm = threshold_metrics(v.y_val, p, esik)
    zf = rate(p[v.maske["zor_farkli"]] <= esik)
    za = rate(p[v.maske["zor_ayni"]] > esik)
    ilg = rate(pu.score(v.ilgisiz_val) <= esik)
    ek = diag_accuracy(pu, v.ek, esik)
    deg, deg_ayr = invariance(pu, v.val, esik)
    tut = consistency_excess(pu, v.val)
    tut_ham = tut
    if getattr(pu, "tavan", False):
        pu.tavan = False
        tut_ham = consistency_excess(pu, v.val)
        pu.tavan = True
    auc = roc_auc(v.y_val, p)
    olcu = {"esik": esik, "val_acc": tm["acc"], "auc": auc, "zor_farkli": zf["oran"], "zor_ayni": za["oran"],
            "ilgisiz_ret": ilg["oran"], "ek_min": min(d["acc"] for d in ek.values()),
            "degismezlik": deg, "tutarlilik": tut, "tutarlilik_ham": tut_ham, "p": tm["p"], "r": tm["r"], "f1": tm["f1"]}
    olcu["gecti"] = [olcu["val_acc"] >= SINIRLAR["val_acc"], olcu["ilgisiz_ret"] >= SINIRLAR["ilgisiz_ret"],
                     olcu["ek_min"] >= SINIRLAR["ek_min"], olcu["degismezlik"] >= SINIRLAR["degismezlik"],
                     olcu["tutarlilik"] <= SINIRLAR["tutarlilik"]]
    if tam:
        lo, hi = bootstrap_ci(roc_auc, v.y_val, p, n=1000, seed=0)
        k, dilim = controlled_auc(v.y_val, p, v.maske["jaccard"], ORTUSME_SINIRLARI)
        guv, ece = reliability_bins(v.y_val, p, n=10)
        olcu.update({"tm": tm, "auc_alt": lo, "auc_ust": hi, "kontrollu_auc": k, "dilimler": dilim,
                     "zf": zf, "za": za, "ilg": ilg, "ek": ek, "deg_ayr": deg_ayr, "guv": guv, "ece": ece,
                     "p_val": p})
    return olcu


def aday_listesi() -> list[dict]:
    out = []
    for art in ARTIRMALAR:
        for oz in OZELLIKLER:
            out.append({"artirma": art, "ozellik": oz, "model": "LR", "tanim": [{"tur": "LR"}]})
            for h in MLP_AYARLARI:
                ad = f"MLP h{h['hidden']} l2={h['l2']:g}"
                out.append({"artirma": art, "ozellik": oz, "model": ad, "tanim": [{"tur": "MLP", **h}]})
                out.append({"artirma": art, "ozellik": oz, "model": f"VE(LR, {ad})",
                            "tanim": [{"tur": "LR"}, {"tur": "MLP", **h}]})
    return out


def sec(sonuclar: list[dict]) -> dict:
    """Önceden yazılmış kural: bütün sınırları geçenler arasında zor 'farklı' reddi en yüksek; eşitlikte AUC."""
    gecen = [r for r in sonuclar if all(r["olcu"]["gecti"])]
    havuz = gecen
    if not gecen:
        en = max(sum(r["olcu"]["gecti"]) for r in sonuclar)
        havuz = [r for r in sonuclar if sum(r["olcu"]["gecti"]) == en]
    return max(havuz, key=lambda r: (round(r["olcu"]["zor_farkli"], 9), r["olcu"]["auc"]))


def aday_adi(a: dict) -> str:
    return f"{a['model']} | {a['ozellik']} | artırma: {a['artirma']}"


def run(ek_artirma: dict | None = None, etiket: str = "") -> dict:
    sv = secim_oku()["soru_vektoru"]
    k = Kaynaklar(sv)
    v = Veri(k, ek_artirma)
    log(f"sınıflandırıcı: fit {len(v.fit_real)} / es {len(v.es_real)} çift; artırma "
        + ", ".join(f"{a} {len(b)}" for a, b in v.artirma.items()) + f"; val ilgisiz {len(v.ilgisiz_val)}")
    sonuclar = []
    for a in aday_listesi():
        pu = egit(v, a["ozellik"], a["artirma"], a["tanim"], ad=aday_adi(a))
        sonuclar.append({**a, "ad": aday_adi(a), "olcu": degerlendir(v, pu)})
    secilen = sec(sonuclar)
    pu = egit(v, secilen["ozellik"], secilen["artirma"], secilen["tanim"], ad=secilen["ad"])
    olcu = degerlendir(v, pu, tam=True)
    pu.save(ART / "model.pkl", {"sv_mod": sv, "aday": {k_: secilen[k_] for k_ in ("artirma", "ozellik", "model",
                                                                                   "tanim")}})
    secim_yaz("siniflandirici", {"ad": secilen["ad"], "esik": olcu["esik"],
                                 "butun_sinirlar": all(secilen["olcu"]["gecti"])})
    (ART / "adaylar.json").write_text(json.dumps(
        [{k_: r[k_] for k_ in ("ad", "artirma", "ozellik", "model")} | {"olcu": r["olcu"]} for r in sonuclar],
        ensure_ascii=False), encoding="utf-8")
    log(f"sınıflandırıcı: seçilen {secilen['ad']} (val acc {olcu['val_acc']:.3f}, AUC {olcu['auc']:.3f}, "
        f"zor farklı {olcu['zor_farkli']:.3f}, ilgisiz {olcu['ilgisiz_ret']:.3f})")
    return {"v": v, "pu": pu, "sonuclar": sonuclar, "secilen": secilen, "olcu": olcu}
