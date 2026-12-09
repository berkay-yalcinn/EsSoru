"""Tohum varyansı: son yapılandırma ve aday ızgarasının seçimi beş tohumla yeniden kurulur (`reports/tohum.md`)."""

import numpy as np

from essoru.extras import ARTIRMA_EKLERI, EKLER, EkOzellik
from essoru.paths import REPORTS
from essoru.pipeline import classifier_step as cs
from essoru.pipeline.common import log, secim_oku, write_report
from essoru.predictor import Kaynaklar
from essoru.report import fmt, md_table

TOHUMLAR = [42, 1, 2, 3, 4]
OLCULER = [("val_acc", "Val doğruluk"), ("auc", "Val AUC"), ("kontrollu_auc", "Kontrollü AUC"),
           ("zor_farkli", "Zor farklı ret"), ("ilgisiz_ret", "İlgisiz ret"), ("ek_min", "Ek farkı en düşük"),
           ("tutarlilik_ham", "Ham tutarlılık aşımı")]


def _son_yapilandirma():
    s = secim_oku()["siniflandirici"]
    ad = s["ad"]
    taban_ad = ad.split(" + ")[0]
    aday = next(a for a in cs.aday_listesi() if cs.aday_adi(a) == taban_ad)
    ekler = [e for e in s.get("ekler", []) if e in EKLER]
    return ad, aday, ekler, s.get("artirma", aday["artirma"])


def run(izgara: bool = True) -> dict:
    ad, aday, ekler, artirma = _son_yapilandirma()
    sv = secim_oku()["soru_vektoru"]
    son, kazanan = {}, {}
    for t in TOHUMLAR:
        k = Kaynaklar(sv, seed=t)
        v = cs.Veri(k, seed=t)
        anahtar = aday["ozellik"]
        for e in ekler:
            yeni = f"{anahtar}+{e}"
            v.featurizer[yeni] = EkOzellik(v.featurizer[anahtar], EKLER[e](k))
            anahtar = yeni
        for kod in set(artirma.split("+")) - set(v.artirma) - {"yok"}:
            uret = next(u for c, u in ARTIRMA_EKLERI.values() if c == kod)
            v.artirma[kod] = uret(v.fit_q, cs.AUG_N, t)
        pu = cs.egit(v, anahtar, artirma, aday["tanim"])
        son[t] = cs.degerlendir(v, pu, tam=True)
        log(f"tohum {t}: acc {son[t]['val_acc']:.3f} AUC {son[t]['auc']:.3f}")
        if izgara:
            sonuc = []
            for a in cs.aday_listesi():
                p = cs.egit(v, a["ozellik"], a["artirma"], a["tanim"])
                sonuc.append({**a, "ad": cs.aday_adi(a), "olcu": cs.degerlendir(v, p)})
            sec = cs.sec(sonuc)
            kazanan[t] = (sec["ad"], all(sec["olcu"]["gecti"]), sum(all(r["olcu"]["gecti"]) for r in sonuc))
            log(f"tohum {t}: ızgara seçimi {sec['ad']}")
    _rapor(ad, son, kazanan)
    return {"son": son, "kazanan": kazanan}


def _rapor(ad, son, kazanan) -> None:
    s = ["# Tohum varyansı (val)", "",
         f"Son yapılandırma ({ad}) beş tohumla yeniden eğitildi. Tohum; erken durma gruplarının ayrımını, "
         "artırma örneklemlerini ve model başlatmasını değiştirir. Tokenizer, embedding ve val kümesi sabittir; "
         "embedding tohum varyansı süre bütçesi nedeniyle ölçülmedi (Leipzig kollu tek eğitim ~7 dakika).", "",
         "## Son yapılandırma", ""]
    satir = [[str(t)] + [fmt(o[a]) for a, _ in OLCULER] + [f"{sum(o['gecti'])}/5"] for t, o in son.items()]
    for ad_, fn in (("ortalama", np.mean), ("std", np.std)):
        satir.append([f"**{ad_}**"] + [fmt(float(fn([o[a] for o in son.values()]))) for a, _ in OLCULER] + [""])
    s.append(md_table(["Tohum"] + [b for _, b in OLCULER] + ["Sınır"], satir))
    auc_std = float(np.std([o["auc"] for o in son.values()]))
    gecen = sum(all(o["gecti"]) for o in son.values())
    s += ["", f"- Bütün sınırları geçen tohum: {gecen}/{len(son)}.",
          f"- Val AUC'nin tohumlar arası standart sapması {fmt(auc_std)}. Ek geliştirmeleri alma kuralındaki "
          f"0,005'lik AUC eşiği bu değerin {'altında' if auc_std > 0.005 else 'üstünde'}; "
          + ("tek tohumla verilen alma kararları bu oynamadan ayırt edilemez." if auc_std > 0.005 else
             "alma kararları tohum oynamasından büyük farklara dayanıyor.")]
    if kazanan:
        s += ["", "## Ön seçim ızgarasının kazananı", "",
              "Aynı tohumla 72 adaylık ızgara yeniden kuruldu ve önceden yazılmış kural uygulandı.", "",
              md_table(["Tohum", "Seçilen aday", "Bütün sınırları geçti", "Sınırları geçen aday sayısı"],
                       [[str(t), a, "evet" if g else "hayır", n] for t, (a, g, n) in kazanan.items()])]
        farkli = len({a for a, _, _ in kazanan.values()})
        s += ["", f"Beş tohumda {farkli} farklı aday seçildi."]
    write_report(REPORTS / "tohum.md", "\n".join(s))
