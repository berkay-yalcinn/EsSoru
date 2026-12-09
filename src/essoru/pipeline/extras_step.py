"""Ek geliştirmeleri öncelik sırasıyla seçilen yapılandırmaya ekleyip val'de ölçer ve kurala göre alır."""

from essoru.corpus import read_tsv
from essoru.evaluation import diag_accuracy
from essoru.extras import ARTIRMA_EKLERI, EK_BILGI, EKLER, EkOzellik
from essoru.paths import ART, DIAG, REPORTS, SEED
from essoru.pipeline import classifier_step as cs
from essoru.pipeline.common import log, secim_yaz, write_report
from essoru.report import fmt, md_table


def _diag_ozet(pu, esik) -> dict:
    out = {}
    for ad in ("ek_farki", "tek_fark", "meydan_okuma", "zorlama"):
        for tur, d in diag_accuracy(pu, read_tsv(DIAG / f"{ad}.tsv"), esik).items():
            out[f"{ad}/{tur}"] = d["acc"]
    return out


def _karar(o, taban) -> bool:
    """Değişiklik 5: bütün sınırlar ve seçim ölçütünde (zor farklı, eşitse AUC + 0,005) üstünlük."""
    if not all(o["gecti"]):
        return False
    if o["zor_farkli"] > taban["zor_farkli"] + 1e-9:
        return True
    return abs(o["zor_farkli"] - taban["zor_farkli"]) < 1e-9 and o["auc"] > taban["auc"] + 0.005


def _gerekce(o, taban) -> str:
    if not all(o["gecti"]):
        return "alınmadı (sınır)"
    return "alındı" if _karar(o, taban) else "alınmadı (ölçüt)"


def uygula(v, k, secilen, olcu) -> dict:
    """Ekleri sırayla dener; alınan her ek sonraki denemelerin tabanı olur. Son puanlayıcıyı döndürür."""
    anahtar, alinan = secilen["ozellik"], []
    taban = dict(olcu, diag=_diag_ozet(_egit(v, secilen, anahtar), olcu["esik"]))
    satirlar = [("seçilen (ek yok)", taban, "–")]
    for ad, kur in EKLER.items():
        yeni = f"{anahtar}+{ad}"
        v.featurizer[yeni] = EkOzellik(v.featurizer[anahtar], kur(k))
        pu = _egit(v, secilen, yeni)
        o = cs.degerlendir(v, pu, tam=True)
        o["diag"] = _diag_ozet(pu, o["esik"])
        satirlar.append((f"+ {ad}", o, _gerekce(o, taban)))
        log(f"ekler: {ad} acc {o['val_acc']:.3f} AUC {o['auc']:.3f} zor farklı {o['zor_farkli']:.3f} "
            f"→ {_gerekce(o, taban)}")
        if _karar(o, taban):
            anahtar, taban = yeni, o
            alinan.append(ad)
    artirma = secilen["artirma"]
    for ad, (kod, uret) in ARTIRMA_EKLERI.items():
        v.artirma[kod] = uret(v.fit_q, cs.AUG_N, SEED)
        deneme = dict(secilen, artirma=f"{artirma}+{kod}")
        pu = _egit(v, deneme, anahtar)
        o = cs.degerlendir(v, pu, tam=True)
        o["diag"] = _diag_ozet(pu, o["esik"])
        satirlar.append((f"+ {ad} ({len(v.artirma[kod])} çift)", o, _gerekce(o, taban)))
        log(f"ekler: {ad} acc {o['val_acc']:.3f} AUC {o['auc']:.3f} zor farklı {o['zor_farkli']:.3f} "
            f"→ {_gerekce(o, taban)}")
        if _karar(o, taban):
            artirma, taban = deneme["artirma"], o
            alinan.append(ad)
    ozellik_ekleri = [a for a in alinan if a in EKLER]
    son = dict(secilen, ozellik=anahtar, artirma=artirma,
               ad=secilen["ad"] + (" + " + ", ".join(alinan) if alinan else ""))
    pu = _egit(v, son, anahtar)
    pu.ad = son["ad"]
    son_olcu = cs.degerlendir(v, pu, tam=True)
    pu.save(ART / "model.pkl", {"sv_mod": k.sv_mod, "ekler": ozellik_ekleri,
                                "aday": {x: son[x] for x in ("artirma", "ozellik", "model", "tanim")}})
    secim_yaz("siniflandirici", {"ad": son["ad"], "esik": son_olcu["esik"], "ekler": alinan,
                                 "artirma": artirma,
                                 "butun_sinirlar": all(son_olcu["gecti"])})
    bilgi = [x for ad in EKLER if ad in EK_BILGI for x in EK_BILGI[ad](k)]
    _rapor(secilen["ad"], satirlar, alinan, bilgi)
    return {"secilen": son, "pu": pu, "olcu": son_olcu, "alinan": alinan}


def _egit(v, secilen, anahtar):
    return cs.egit(v, anahtar, secilen["artirma"], secilen["tanim"], ad=secilen["ad"])


def _rapor(ad, satirlar, alinan, bilgi) -> None:
    s = ["# Ek geliştirmeler (val)", "",
         f"Ekler öncelik sırasıyla seçilen yapılandırmaya ({ad}) eklendi; model ve artırma aynı, eşik val'de "
         "yeniden seçildi. Alınan her ek sonraki satırların tabanıdır. Alınma kuralı `docs/secim_kurali.md` "
         "değişiklik 5'te, ölçümden önce yazıldı: bütün sınırlar ve zor 'farklı' reddinde üstünlük; eşitse val "
         "AUC'sinde 0,005'ten büyük artış.", "",
         f"**Alınan ekler:** {', '.join(alinan) if alinan else 'yok'}.", "",
         md_table(["Satır", "Val doğruluk", "Val AUC", "Kontrollü AUC", "Zor farklı ret", "İlgisiz ret",
                   "Ek farkı en düşük", "Sınır", "Karar"],
                  [[e, fmt(o["val_acc"]), fmt(o["auc"]), fmt(o["kontrollu_auc"]), fmt(o["zor_farkli"]),
                    fmt(o["ilgisiz_ret"]), fmt(o["ek_min"]), f"{sum(o['gecti'])}/5", g] for e, o, g in satirlar]),
         "", "Val AUC farkları bootstrap aralıklarının (±0,03 civarı) içinde; alınma kararı önceden yazılmış "
         "kurala göredir, farkın anlamlı olduğu anlamına gelmez.", "",
         "## Tanı setleri (tür başına doğruluk; yalnızca rapor)", ""]
    turler = sorted(satirlar[0][1]["diag"])
    s.append(md_table(["Set/tür"] + [e for e, _, _ in satirlar],
                      [[t] + [fmt(o["diag"][t]) for _, o, _ in satirlar] for t in turler]))
    s += ["", "## Eklere özgü ölçümler", ""] + bilgi
    write_report(REPORTS / "ekler.md", "\n".join(s))
