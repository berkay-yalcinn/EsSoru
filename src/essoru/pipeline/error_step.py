"""Hata analizi: son modelin val hataları ölçülebilir kategorilere ayrılır (`reports/hata_analizi.md`)."""

from collections import Counter

import numpy as np

from essoru.corpus import pairs
from essoru.extras import sayi_degerleri
from essoru.features import content_words, has_negation
from essoru.paths import PROC, REPORTS
from essoru.pipeline.common import jaccard, log, write_report
from essoru.predictor import load_predictor
from essoru.qtype import question_type
from essoru.report import fmt, md_table
from essoru.text import normalize


def kategoriler(q1: str, q2: str) -> list[str]:
    """Bir çiftin taşıdığı ölçülebilir özellikler; bir çift birden çok kategoriye girebilir."""
    out = []
    j = jaccard(normalize(q1), normalize(q2))
    out.append("örtüşme ≥ 0,35" if j >= 0.35 else "örtüşme 0,10–0,35" if j >= 0.10 else "örtüşme < 0,10")
    t1, t2 = question_type(q1), question_type(q2)
    out.append("aynı soru türü" if t1 == t2 else "farklı soru türü")
    if "diger" in (t1, t2):
        out.append("türü belirsiz (diğer)")
    if has_negation(q1) != has_negation(q2):
        out.append("olumsuzluk uyuşmuyor")
    if sayi_degerleri(q1) or sayi_degerleri(q2):
        out.append("sayı içeriyor")
    a, b = content_words(q1), content_words(q2)
    if min(len(a), len(b)) <= 1:
        out.append("bir taraf en çok 1 içerik kelimesi")
    if len(a - b) == 1 and len(b - a) == 1:
        out.append("tek içerik kelimesi farklı")
    if not (a & b):
        out.append("ortak içerik kelimesi yok")
    return out


def run() -> dict:
    pu = load_predictor()
    val = pairs(PROC, "val")
    y = np.array([c["label"] for c in val])
    p = pu.score([(c["q1"], c["q2"]) for c in val])
    t = (p > pu.esik).astype(int)
    hepsi, yp, yn = Counter(), Counter(), Counter()
    for c, yi, ti in zip(val, y, t):
        for k in kategoriler(c["q1"], c["q2"]):
            hepsi[k] += 1
            if yi == 0 and ti == 1:
                yp[k] += 1
            if yi == 1 and ti == 0:
                yn[k] += 1
    n_yp, n_yn = int(((y == 0) & (t == 1)).sum()), int(((y == 1) & (t == 0)).sum())
    satir = [[k, hepsi[k], yp[k], yn[k], fmt((yp[k] + yn[k]) / hepsi[k])]
             for k in sorted(hepsi, key=lambda k: -(yp[k] + yn[k]) / hepsi[k])]
    olumsuz_q = sorted({q for c in val if has_negation(c["q1"]) != has_negation(c["q2"])
                        for q in (c["q1"], c["q2"]) if has_negation(q)})
    gruplar = Counter()
    for c, yi, ti in zip(val, y, t):
        if yi != ti:
            gruplar[c["grup"]] += 1
    s = ["# Hata analizi (val)", "",
         f"Son model: {pu.ad}. Eşik {fmt(pu.esik)} (val'de seçildi). {len(val)} çiftte {n_yp} yanlış 'aynı', "
         f"{n_yn} yanlış 'farklı'. Kategoriler otomatik ölçülür; bir çift birden çok kategoriye girebilir.", "",
         md_table(["Kategori", "Çift", "Yanlış 'aynı'", "Yanlış 'farklı'", "Hata oranı"], satir), "",
         f"Olumsuzluğu uyuşmayan çiftlerde olumsuz algılanan farklı soru sayısı: {len(olumsuz_q)}. "
         "Algılanan sorular (olumsuzluk algılayıcısının doğru çalışıp çalışmadığı buradan okunur):", ""]
    s += [f"- {q}" for q in olumsuz_q]
    s += ["",
         "## Hataların gruplara dağılımı", "",
         "Val 8 gruptan oluşur (çiftlerle bağlı sorular tek grup). Hataların az sayıda gruba yığılması, ölçülerin "
         "birkaç konuya bağlı olduğunu gösterir.", "",
         md_table(["Grup", "Hata"], [[g, n] for g, n in gruplar.most_common()]), ""]
    for ad, maske in (("Yanlış 'aynı' (en yüksek puanlı)", (y == 0) & (t == 1)),
                      ("Yanlış 'farklı' (en düşük puanlı)", (y == 1) & (t == 0))):
        idx = np.where(maske)[0]
        idx = idx[np.argsort(-p[idx])] if "aynı" in ad.split()[1] else idx[np.argsort(p[idx])]
        s += [f"## {ad}", "",
              md_table(["Soru A", "Soru B", "Puan", "Kategoriler"],
                       [[val[i]["q1"], val[i]["q2"], fmt(p[i]), ", ".join(kategoriler(val[i]["q1"], val[i]["q2"]))]
                        for i in idx[:10]]), ""]
    write_report(REPORTS / "hata_analizi.md", "\n".join(s))
    log(f"hata analizi: {n_yp} yanlış aynı, {n_yn} yanlış farklı")
    return {"yanlis_ayni": n_yp, "yanlis_farkli": n_yn}
