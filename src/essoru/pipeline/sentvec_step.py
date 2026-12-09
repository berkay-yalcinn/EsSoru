"""Soru vektörü ve TF-IDF adımı: seçeneklerin val ile karşılaştırılması."""

import numpy as np

from essoru.bpe import BPE
from essoru.corpus import pairs, turkqp_questions
from essoru.embedding import SubwordEmbedding
from essoru.paths import ART, FIGS, PROC, REPORTS
from essoru.pipeline.common import jaccard, log, score_report, secim_yaz, write_report
from essoru.plots import dot_plot
from essoru.report import aralik, fmt, md_table
from essoru.sentvec import MODLAR, SentenceEncoder
from essoru.text import words
from essoru.tfidf import TfIdf

ACIKLAMA = {
    "ortalama": "kelime vektörlerinin düz ortalaması",
    "tfidf": "idf ağırlıklı ortalama",
    "sif": "SIF ağırlıklı ortalama, a/(a+p(w)), a=1e-3",
    "ortalama_pc": "ortalama, ortak yön çıkarılmış",
    "tfidf_pc": "idf ağırlıklı, ortak yön çıkarılmış",
    "sif_pc": "SIF ağırlıklı, ortak yön çıkarılmış",
}


def kaynaklar():
    """Seçilmiş embedding, BPE ve train'den öğrenilmiş TF-IDF'ler."""
    emb = SubwordEmbedding.load(ART / "embedding.npz")
    bpe = BPE.load(ART / "bpe.json")
    train_q = turkqp_questions(PROC, "train")
    tf_kelime = TfIdf(words).fit(train_q)
    tf_bpe = TfIdf(bpe.encode).fit(train_q)
    return emb, bpe, train_q, tf_kelime, tf_bpe


def run() -> str:
    emb, bpe, train_q, tf_kelime, tf_bpe = kaynaklar()
    vp = pairs(PROC, "val")
    y = np.array([p["label"] for p in vp])
    o = np.array([jaccard(p["n1"], p["n2"]) for p in vp])
    sonuc = {}
    for mod in MODLAR:
        enc = SentenceEncoder(emb, mod, tfidf=tf_kelime).fit(train_q)
        s = [enc.cosine(p["q1"], p["q2"]) for p in vp]
        sonuc[mod] = score_report(y, s, o)
    secilen = max(MODLAR, key=lambda m: sonuc[m]["auc"])
    secim_yaz("soru_vektoru", secilen)
    log(f"soru vektörü: seçilen {secilen} (val AUC {sonuc[secilen]['auc']:.3f})")
    taban = {
        "TF-IDF kelime": score_report(y, [tf_kelime.cosine(p["q1"], p["q2"]) for p in vp], o),
        "TF-IDF BPE": score_report(y, [tf_bpe.cosine(p["q1"], p["q2"]) for p in vp], o),
        "kelime Jaccard": score_report(y, o, o),
    }
    _rapor_sv(sonuc, secilen, taban)
    _rapor_tfidf(taban, tf_kelime, tf_bpe, bpe)
    return secilen


def _rapor_sv(sonuc, secilen, taban) -> None:
    s = ["# Soru vektörü", "",
         "Soru vektörü seçilen embedding'in kelime vektörlerinden kurulur. Ortak yön (ilk temel bileşen) "
         "yalnızca train sorularından hesaplanır. Seçim kuralı: val ROC-AUC'si en yüksek seçenek.", ""]
    satir = []
    for m in sorted(MODLAR, key=lambda m: -sonuc[m]["auc"]):
        r = sonuc[m]
        satir.append([m + (" **(seçildi)**" if m == secilen else ""), ACIKLAMA[m],
                      aralik(r["auc"], r["auc_alt"], r["auc_ust"]), fmt(r["kontrollu_auc"])])
    for ad, r in taban.items():
        satir.append([f"kıyas: {ad}", "", aralik(r["auc"], r["auc_alt"], r["auc_ust"]), fmt(r["kontrollu_auc"])])
    s.append(md_table(["Seçenek", "Açıklama", "Val ROC-AUC [%95]", "Kontrollü AUC"], satir))
    adlar = sorted(MODLAR, key=lambda m: sonuc[m]["auc"])
    dot_plot(adlar, [sonuc[m]["auc"] for m in adlar], FIGS / "soru_vektoru.svg", "Soru vektörü seçenekleri",
             "val ROC-AUC", alt=[sonuc[m]["auc_alt"] for m in adlar], ust=[sonuc[m]["auc_ust"] for m in adlar])
    en, en_kucuk = sonuc[secilen]["auc"], min(r["auc"] for r in sonuc.values())
    s += ["", "![soru vektörü](grafikler/soru_vektoru.svg)", "",
          f"Seçenekler arasındaki en büyük fark {fmt(en - en_kucuk)}; seçilenin bootstrap yarı genişliği "
          f"{fmt((sonuc[secilen]['auc_ust'] - sonuc[secilen]['auc_alt']) / 2)}.", "",
          "## Örtüşme dilimlerinde AUC (seçilen seçenek)", ""]
    s.append(_dilim_tablosu(sonuc[secilen]))
    write_report(REPORTS / "soru_vektoru.md", "\n".join(s))


def _dilim_tablosu(r) -> str:
    sinir = ["< 0,10", "0,10–0,20", "0,20–0,35", "≥ 0,35"]
    return md_table(["Jaccard dilimi", "Çift", "Pozitif", "AUC"],
                    [[sinir[d["dilim"]], d["sayi"], d["pozitif"], fmt(d["auc"])] for d in r["dilimler"]])


def _rapor_tfidf(taban, tf_kelime, tf_bpe, bpe) -> None:
    s = ["# TF-IDF kıyas tabanları", "",
         "Alt doğrusal tf (1 + log tf), düzleştirilmiş idf (log((1+N)/(1+df)) + 1), L2 norm. "
         "Belgeler: train'deki benzersiz sorular. Görülmemiş parça en yüksek idf'i alır.", ""]
    s.append(md_table(["Yöntem", "Val ROC-AUC [%95]", "Kontrollü AUC"],
                      [[ad, aralik(r["auc"], r["auc_alt"], r["auc_ust"]), fmt(r["kontrollu_auc"])]
                       for ad, r in taban.items()]))
    for ad, r in [("TF-IDF kelime", taban["TF-IDF kelime"]), ("TF-IDF BPE", taban["TF-IDF BPE"])]:
        s += ["", f"### {ad}: örtüşme dilimlerinde AUC", "", _dilim_tablosu(r)]
    en_dusuk = sorted(tf_kelime.idf.items(), key=lambda x: x[1])[:12]
    s += ["", "## En düşük idf'li kelimeler (soru kalıbı ve dolgu)", "",
          ", ".join(f"{w} ({fmt(v, 2)})" for w, v in en_dusuk), "",
          f"Kelime sözlüğü {fmt(len(tf_kelime.idf))}, BPE parça sözlüğü {fmt(len(tf_bpe.idf))} "
          f"(BPE sözlük boyutu {fmt(len(bpe.vocab))}).", ""]
    write_report(REPORTS / "tfidf.md", "\n".join(s))
