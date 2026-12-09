"""Sınıflandırıcı adımını çalıştırır; MLP seçimi, değerlendirme ve ablation raporlarını yazar."""

import numpy as np

from essoru.corpus import read_tsv
from essoru.evaluation import diag_accuracy
from essoru.extras import EKLER
from essoru.paths import DIAG, FIGS, REPORTS
from essoru.pipeline import classifier_step as cs
from essoru.pipeline import error_step, extras_step
from essoru.pipeline.common import log, write_report
from essoru.plots import dot_plot, reliability_plot
from essoru.report import aralik, fmt, md_table

TANI = {"ek_farki": "seçim", "tek_fark": "yalnızca rapor", "meydan_okuma": "yalnızca rapor",
        "zorlama": "yalnızca rapor"}


class Taban:
    """Kıyas tabanı: ham benzerlik puanı, eşik val'de seçilir."""

    def __init__(self, ad, fn):
        self.ad, self.fn, self.esik = ad, fn, 0.5

    def score(self, ciftler):
        return np.array([self.fn(a, b) for a, b in ciftler], dtype=float)


def tabanlar(v: cs.Veri) -> list[Taban]:
    k = v.k
    return [Taban("hepsine 'aynı'", lambda a, b: 1.0),
            Taban("TF-IDF kelime", k.tf_kelime.cosine),
            Taban("TF-IDF BPE", k.tf_bpe.cosine),
            Taban(f"embedding kosinüs ({k.sv_mod})", k.encoder.cosine)]


def _sinir_hucre(olcu) -> str:
    return f"{sum(olcu['gecti'])}/5"


def run() -> dict:
    r = cs.run()
    v, sonuclar, secilen = r["v"], r["sonuclar"], r["secilen"]
    _mlp_secimi(sonuclar, secilen)
    e = extras_step.uygula(v, v.k, secilen, r["olcu"])
    pu, olcu, secilen = e["pu"], e["olcu"], e["secilen"]
    tab = [(t, cs.degerlendir(v, t, tam=True)) for t in tabanlar(v)]
    en_lr = max((x for x in sonuclar if x["model"] == "LR"), key=lambda x: x["olcu"]["auc"])
    lr_pu = cs.egit(v, en_lr["ozellik"], en_lr["artirma"], en_lr["tanim"], ad=en_lr["ad"])
    lr_olcu = cs.degerlendir(v, lr_pu, tam=True)
    _degerlendirme(v, pu, olcu, tab, (lr_pu, lr_olcu), secilen)
    _ablation(v, secilen, olcu, e["alinan"])
    error_step.run()
    return {**r, "pu": pu, "olcu": olcu, "secilen": secilen}


def _mlp_secimi(sonuclar, secilen) -> None:
    s = ["# Sınıflandırıcı ve MLP seçimi", "",
         "Bütün adaylar train'in %85'lik 'fit' gruplarıyla eğitilir; erken durma ve Platt kalibrasyonu train'in "
         "%15'lik 'erken durma' gruplarındaki gerçek çiftlerle yapılır (yapay örnek eklenmez). Eşik val'de "
         "doğruluğu en yükselten değerdir. Seçim kuralı `docs/secim_kurali.md` içinde önceden yazıldı.", "",
         "Kabul sınırları: val doğruluğu ≥ 0,78; ilgisiz ret ≥ 0,90; ek farkı her türde ≥ 0,85; "
         "değişmezlik ≥ 0,95; tutarlılık aşımı ≤ 0,10.", "",
         "Puan tavanı: her adayda bir çiftin puanı, iki sorunun kendisiyle aldığı ham puanların küçüğüyle "
         "sınırlanır (puan(a,b) ≤ min(m(a,a), m(b,b))). 'Tutarlılık aşımı' tavanlı puanla, 'ham tutarlılık "
         "aşımı' tavansız model puanıyla ölçülür; tavan bu nedenle ilk sütunu yapı gereği 0 yapar, modelin kendi "
         "tutarsızlığı ikinci sütunda görülür (bkz. `docs/secim_kurali.md`, değişiklik 4).", "",
         "Aday uzayı: 4 artırma (yok / soru=kendisi + tür değiştirme / + ilgisiz negatif / + olumsuzlama) × "
         "2 özellik kümesi "
         "(temel 17 özellik / + soru vektörü |u−v| ve u⊙v) × 9 model (LR, 4 MLP, 4 VE birleşimi) = "
         f"{len(sonuclar)} aday. MLP: tek gizli katman, tanh, Adam (lr 0,005), en çok 300 dönem, sabır 20.", "",
         f"**Seçilen:** {secilen['ad']}" + ("" if all(secilen["olcu"]["gecti"]) else
                                            " — hiçbir aday bütün sınırları geçmedi; geri dönüş kuralı uygulandı."),
         "", "## Bütün adaylar (zor 'farklı' reddine göre sıralı)", ""]
    satir = []
    for x in sorted(sonuclar, key=lambda x: (-sum(x["olcu"]["gecti"]), -x["olcu"]["zor_farkli"], -x["olcu"]["auc"])):
        o = x["olcu"]
        satir.append([("**" + x["ad"] + "**") if x["ad"] == secilen["ad"] else x["ad"], _sinir_hucre(o),
                      fmt(o["val_acc"]), fmt(o["auc"]), fmt(o["zor_farkli"]), fmt(o["zor_ayni"]),
                      fmt(o["ilgisiz_ret"]), fmt(o["ek_min"]), fmt(o["degismezlik"]), fmt(o["tutarlilik"]),
                      fmt(o["tutarlilik_ham"])])
    s.append(md_table(["Aday", "Sınır", "Val doğruluk", "Val AUC", "Zor farklı ret", "Zor aynı kabul",
                       "İlgisiz ret", "Ek farkı en düşük", "Değişmezlik", "Tutarlılık aşımı",
                       "Ham tutarlılık aşımı"], satir))
    gecen = [x for x in sonuclar if all(x["olcu"]["gecti"])]
    s += ["", f"Bütün sınırları geçen aday sayısı: {len(gecen)} / {len(sonuclar)}.", ""]
    for i, ad in enumerate(["val doğruluğu", "ilgisiz ret", "ek farkı", "değişmezlik", "tutarlılık"]):
        n = sum(x["olcu"]["gecti"][i] for x in sonuclar)
        s.append(f"- {ad} sınırını geçen: {n}")
    write_report(REPORTS / "mlp_secimi.md", "\n".join(s))


def _ozet_satir(ad, o) -> list:
    return [ad, fmt(o["esik"]), aralik(o["tm"]["acc"], o["tm"]["acc_alt"], o["tm"]["acc_ust"]), fmt(o["p"]),
            fmt(o["r"]), fmt(o["f1"]), aralik(o["auc"], o["auc_alt"], o["auc_ust"]), fmt(o["kontrollu_auc"])]


def _gozlemler(tab, olcu) -> list[str]:
    """Tablodaki sayılardan üretilen kısa gözlemler."""
    ad, en = max(((t.ad, o) for t, o in tab), key=lambda x: x[1]["auc"])
    out = []
    ortusur = not (olcu["auc_alt"] > en["auc_ust"] or en["auc_alt"] > olcu["auc_ust"])
    out.append(f"- En iyi tek ölçü {ad}: AUC {fmt(en['auc'])}; seçilen {fmt(olcu['auc'])}. %95 aralıkları "
               + ("örtüşüyor; fark bu val boyutuyla ayırt edilemiyor." if ortusur else "örtüşmüyor."))
    out.append(f"- Doğrulukta seçilen {fmt(olcu['val_acc'])}, {ad} {fmt(en['tm']['acc'])}.")
    son, son_en = olcu["dilimler"][-1], en["dilimler"][-1]
    durum = ("seçilen bu dilimde açıkça daha zayıf" if son["auc"] < son_en["auc"] - 0.05 else
             "seçilen bu dilimde açıkça daha iyi" if son["auc"] > son_en["auc"] + 0.05 else "fark küçük")
    out.append(f"- En yüksek örtüşme diliminde (≥ 0,35, n={son['sayi']}) seçilen {fmt(son['auc'])}, {ad} "
               f"{fmt(son_en['auc'])}: {durum}.")
    out.append(f"- Zor 'farklı' kümesi yalnızca {olcu['zf']['n']} çift; bu ölçüdeki farklar aralıklarıyla "
               "birlikte okunmalı.")
    return out


def _degerlendirme(v, pu, olcu, tab, lr, secilen) -> None:
    s = ["# Değerlendirme (val)", "",
         f"Val: {len(v.val)} çift ({int(v.y_val.sum())} 'aynı'). Bütün eşikler val doğruluğuna göre seçildi; bu "
         "nedenle val doğrulukları iyimserdir, tarafsız ölçüm test raporundadır. Aralıklar: doğruluk için "
         "Wilson, AUC için 1000 örnekli bootstrap (%95).", "", "## Yöntemler", ""]
    satir = [_ozet_satir(t.ad, o) for t, o in tab]
    satir.append(_ozet_satir(f"en iyi LR ({lr[0].ad})", lr[1]))
    satir.append(_ozet_satir(f"**seçilen: {secilen['ad']}**", olcu))
    s.append(md_table(["Yöntem", "Eşik", "Doğruluk [%95]", "P", "R", "F1", "ROC-AUC [%95]", "Kontrollü AUC"],
                      satir))
    tum = [(t.ad, o) for t, o in tab] + [("en iyi LR", lr[1]), ("seçilen", olcu)]
    s += ["", "**Ölçülen gözlemler:**", ""] + _gozlemler(tab, olcu)
    dot_plot([a for a, _ in tum], [o["auc"] for _, o in tum], FIGS / "degerlendirme_auc.svg",
             "Val ROC-AUC", "ROC-AUC", alt=[o["auc_alt"] for _, o in tum], ust=[o["auc_ust"] for _, o in tum])
    s += ["", "![auc](grafikler/degerlendirme_auc.svg)", "", "## Örtüşmeye göre kontrollü AUC (dilim içi)", ""]
    sinir = ["< 0,10", "0,10–0,20", "0,20–0,35", "≥ 0,35"]
    s.append(md_table(["Yöntem"] + sinir, [[ad] + [f"{fmt(d['auc'])} (n={d['sayi']})" for d in o["dilimler"]]
                                          for ad, o in tum]))
    s += ["", "## Zor çiftler ve kısayol denetimleri", "",
          "Zor 'farklı': etiket 0 ve Jaccard ≥ 0,25; zor 'aynı': etiket 1 ve Jaccard ≤ 0,15; ilgisiz: val "
          "sorularından aynı türde, ortak içerik kelimesi olmayan, 'aynı' bağıyla bağlı olmayan çiftler.", ""]
    satir = []
    for ad, o in tum:
        satir.append([ad, f"{aralik(o['zf']['oran'], o['zf']['alt'], o['zf']['ust'])} (n={o['zf']['n']})",
                      f"{aralik(o['za']['oran'], o['za']['alt'], o['za']['ust'])} (n={o['za']['n']})",
                      f"{aralik(o['ilg']['oran'], o['ilg']['alt'], o['ilg']['ust'])} (n={o['ilg']['n']})",
                      fmt(o["degismezlik"]), fmt(o["tutarlilik"]), fmt(o["tutarlilik_ham"])])
    s.append(md_table(["Yöntem", "Zor 'farklı' doğru ret", "Zor 'aynı' doğru kabul", "İlgisiz doğru ret",
                       "Değişmezlik", "Tutarlılık aşımı", "Ham tutarlılık aşımı"], satir))
    s += ["", "## Değişmezlik ayrıntısı (seçilen)", "",
          md_table(["Bozulma", "Kararın değişmediği oran"], [[a, fmt(x)] for a, x in olcu["deg_ayr"].items()]),
          "", "## Kalibrasyon (seçilen, val)", ""]
    reliability_plot(olcu["guv"], FIGS / "kalibrasyon.svg", "Güvenilirlik diyagramı (val)")
    s.append(md_table(["Dilim", "Çift", "Ortalama tahmin", "Gerçek 'aynı' oranı"],
                      [[f"{fmt(d['alt'], 1)}–{fmt(d['ust'], 1)}", d["sayi"], fmt(d["ort_tahmin"]),
                        fmt(d["gercek_oran"])] for d in olcu["guv"]]))
    s += ["", f"Beklenen kalibrasyon hatası (ECE): {fmt(olcu['ece'])}.", "", "![kalibrasyon](grafikler/kalibrasyon.svg)",
          "", "## Tanı setleri", "",
          "Tanı setleri Claude tarafından elle yazıldı; eğitimde kullanılmaz. Rolleri önceden sabitlendi.", ""]
    for ad, rol in TANI.items():
        satirlar = read_tsv(DIAG / f"{ad}.tsv")
        turler = sorted({x["tur"] for x in satirlar})
        sonuc = {"seçilen": diag_accuracy(pu, satirlar, olcu["esik"])}
        for t, o in tab[1:]:
            sonuc[t.ad] = diag_accuracy(t, satirlar, o["esik"])
        s += [f"### {ad}.tsv ({rol}, {len(satirlar)} çift)", ""]
        s.append(md_table(["Tür", "n"] + list(sonuc),
                          [[t, sonuc["seçilen"][t]["n"]] + [fmt(sonuc[k][t]["acc"]) for k in sonuc]
                           for t in turler]))
        s.append("")
    kis = [x for x in read_tsv(DIAG / "zorlama.tsv") + read_tsv(DIAG / "meydan_okuma.tsv") if x["tur"] == "kisaltma"]
    p = pu.score([(x["q1"], x["q2"]) for x in kis])
    s += ["## Kısaltma (çözülmedi olarak izleniyor)", "",
          md_table(["Kısa girdi", "Tam soru", "Puan", "Karar"],
                   [[x["q1"], x["q2"], fmt(pi), "aynı" if pi > olcu["esik"] else "farklı"] for x, pi in zip(kis, p)]),
          ""]
    s += ["## Hata örnekleri (seçilen, val)", ""]
    pv = olcu["p_val"]
    yanlis_poz = np.argsort(-(pv * (v.y_val == 0)))[:8]
    yanlis_neg = np.argsort(pv + (v.y_val == 0) * 10)[:8]
    satir = []
    for i in yanlis_poz:
        if v.y_val[i] == 0 and pv[i] > olcu["esik"]:
            satir.append(["yanlış 'aynı'", v.val[i]["q1"], v.val[i]["q2"], fmt(pv[i])])
    for i in yanlis_neg:
        if v.y_val[i] == 1 and pv[i] <= olcu["esik"]:
            satir.append(["yanlış 'farklı'", v.val[i]["q1"], v.val[i]["q2"], fmt(pv[i])])
    s.append(md_table(["Tür", "Soru A", "Soru B", "Puan"], satir))
    write_report(REPORTS / "degerlendirme.md", "\n".join(s))


GRUPLAR = {
    "benzerlik": ["sv_kos", "tfidf_kelime", "tfidf_bpe", "jaccard", "icerik_jaccard", "harf3_jaccard"],
    "soru türü": ["tur_ayni", "tur_cakisma", "tur_egilim"],
    "fark özellikleri": ["fark_payi", "fark_hiza_ort", "fark_hiza_min", "sayi_uyusmaz", "olumsuz_uyusmaz",
                         "tek_tarafli", "icerik_bos"],
    "embedding benzerliği": ["sv_kos"],
    "TF-IDF": ["tfidf_kelime", "tfidf_bpe"],
}


def _ablation(v, secilen, olcu, alinan=()) -> None:
    isim = v.featurizer[secilen["ozellik"]].names
    gruplar = dict(GRUPLAR)
    for ad in [a for a in alinan if a in EKLER]:
        gruplar[f"ek: {ad}"] = [n for n, _ in EKLER[ad](v.k)]
    satir = [["seçilen (tam)", fmt(olcu["val_acc"]), fmt(olcu["auc"]), fmt(olcu["zor_farkli"]),
              fmt(olcu["ilgisiz_ret"]), fmt(olcu["ek_min"]), fmt(olcu["degismezlik"]), fmt(olcu["tutarlilik"]), fmt(olcu["tutarlilik_ham"])]]

    def ekle(ad, pu):
        o = cs.degerlendir(v, pu)
        satir.append([ad, fmt(o["val_acc"]), fmt(o["auc"]), fmt(o["zor_farkli"]), fmt(o["ilgisiz_ret"]),
                      fmt(o["ek_min"]), fmt(o["degismezlik"]), fmt(o["tutarlilik"]), fmt(o["tutarlilik_ham"])])

    for g, ozl in gruplar.items():
        sutun = [i for i, n in enumerate(isim) if n not in ozl]
        ekle(f"− {g}", cs.egit(v, secilen["ozellik"], secilen["artirma"], secilen["tanim"], sutun=sutun))
    parca = secilen["artirma"].split("+") if secilen["artirma"] != "yok" else []
    for p in parca:
        kalan = [x for x in parca if x != p]
        ekle(f"− artırma: {p}", cs.egit(v, secilen["ozellik"], "+".join(kalan) or "yok", secilen["tanim"]))
    if len(secilen["tanim"]) == 2:
        for t in secilen["tanim"]:
            ekle(f"yalnızca {t['tur']}", cs.egit(v, secilen["ozellik"], secilen["artirma"], [t]))
    s = ["# Ablation (val)", "", f"Seçilen aday: {secilen['ad']}. Her satırda bir bileşen çıkarılıp model "
         "aynı ayarla yeniden eğitildi; eşik her satırda val'de yeniden seçildi.", "",
         md_table(["Değişiklik", "Val doğruluk", "Val AUC", "Zor farklı ret", "İlgisiz ret", "Ek farkı en düşük",
                   "Değişmezlik", "Tutarlılık aşımı", "Ham tutarlılık aşımı"], satir)]
    write_report(REPORTS / "ablation.md", "\n".join(s))
    log("raporlar yazıldı: mlp_secimi, degerlendirme, ablation")
