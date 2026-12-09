"""Tokenizer adımı: korpus × sözlük boyutu karşılaştırması, morfem sınırı ölçümü ve seçim."""

import json
import shutil
import time
from collections import defaultdict

import numpy as np

from essoru.bpe import BPE, word_frequencies
from essoru.corpus import KORPUSLAR, build_corpus, pairs, turkqp_questions
from essoru.morph import boundary_scores, load_morph_set
from essoru.paths import ART, DIAG, PROC, REPORTS
from essoru.pipeline.common import (
    config_hash, jaccard, log, paralel, score_report, secim_yaz, write_report,
)
from essoru.report import aralik, fmt, md_table
from essoru.text import words
from essoru.tfidf import TfIdf

BOYUTLAR = (1000, 4000, 8000)
# Leipzig tam olarak kullanılır; BPE eğitimi hızlı olduğu için alt örnekleme gerekmez.
LEIPZIG_TAM = 0


def _calistir(cfg: dict) -> dict:
    anahtar = config_hash(cfg)
    klasor = ART / "bpe"
    klasor.mkdir(parents=True, exist_ok=True)
    sonuc_yolu = klasor / f"{anahtar}.json"
    if sonuc_yolu.exists():
        return json.loads(sonuc_yolu.read_text(encoding="utf-8"))
    t = time.perf_counter()
    korpus = build_corpus(PROC, cfg["korpus"], leipzig_n=LEIPZIG_TAM)
    frek = word_frequencies(korpus)
    esik = 2 if cfg["korpus"] == "soru" else 50
    b = BPE().train(frek, cfg["boyut"], min_char_freq=esik)
    sure = time.perf_counter() - t
    b.save(klasor / f"{anahtar}_model.json")

    morf = load_morph_set(DIAG / "morfem.tsv")
    altin = {w: s for w, s, _ in morf}
    tahmin = {w: b.encode_word(w) for w in altin}
    p, r, f, tam = boundary_scores(altin, tahmin)
    tur_f1 = {}
    turler = defaultdict(dict)
    for w, s, tur in morf:
        turler[tur][w] = s
    for tur, a in turler.items():
        tur_f1[tur] = boundary_scores(a, {w: tahmin[w] for w in a})[2]

    val_soru = turkqp_questions(PROC, "val")
    val_kelime = [w for q in val_soru for w in words(q)]
    parca = [b.encode_word(w) for w in val_kelime]
    unk = sum(1 for ps in parca for x in ps if x not in b.vocab)
    toplam_parca = sum(len(ps) for ps in parca)

    tf = TfIdf(b.encode).fit(turkqp_questions(PROC, "train"))
    vp = pairs(PROC, "val")
    y = [p_["label"] for p_ in vp]
    s = [tf.cosine(p_["q1"], p_["q2"]) for p_ in vp]
    o = [jaccard(p_["n1"], p_["n2"]) for p_ in vp]
    rap = score_report(y, s, o)
    sonuc = {**cfg, "anahtar": anahtar, "sure": sure, "sozluk": len(b.vocab), "birlesme": len(b.merges),
             "morf_p": p, "morf_r": r, "morf_f1": f, "morf_tam": tam, "tur_f1": tur_f1,
             "parca_kelime": toplam_parca / max(1, len(val_kelime)), "unk_orani": unk / max(1, toplam_parca),
             "val_auc": rap["auc"], "val_auc_alt": rap["auc_alt"], "val_auc_ust": rap["auc_ust"],
             "val_kontrollu_auc": rap["kontrollu_auc"],
             "ornek": {w: tahmin[w] for w in ["kitaplarımdan", "başvurabilirim", "üniversitemizde",
                                               "burslarım", "artırılacak", "yemekhanede"]}}
    sonuc_yolu.write_text(json.dumps(sonuc, ensure_ascii=False), encoding="utf-8")
    return sonuc


def sec(sonuclar: list[dict]) -> dict:
    """Önceden yazılmış kural: en yüksek val AUC; 0,005 içinde kalanlarda morfem F1'i yüksek olan."""
    en = max(r["val_auc"] for r in sonuclar)
    adaylar = [r for r in sonuclar if r["val_auc"] >= en - 0.005]
    return max(adaylar, key=lambda r: (r["morf_f1"], r["val_auc"]))


def run() -> dict:
    isler = [{"korpus": k, "boyut": v} for k in KORPUSLAR for v in BOYUTLAR]
    log(f"tokenizer: {len(isler)} yapılandırma paralel eğitiliyor")
    sonuclar = paralel(_calistir, isler)
    secilen = sec(sonuclar)
    shutil.copy(ART / "bpe" / f"{secilen['anahtar']}_model.json", ART / "bpe.json")
    secim_yaz("bpe", {"korpus": secilen["korpus"], "boyut": secilen["boyut"], "anahtar": secilen["anahtar"],
                      "val_auc": secilen["val_auc"]})
    log(f"tokenizer: seçilen {secilen['korpus']} / {secilen['boyut']} (val AUC {secilen['val_auc']:.3f})")
    _rapor(sonuclar, secilen)
    return secilen


def _yorum(sonuclar: list[dict], secilen: dict) -> list[str]:
    """Yorum cümlelerini ölçülen sayılardan kurar."""
    aucs = [r["val_auc"] for r in sonuclar]
    fark = max(aucs) - min(aucs)
    yari = (secilen["val_auc_ust"] - secilen["val_auc_alt"]) / 2
    out = [f"- Yapılandırmalar arasında en büyük val AUC farkı {fmt(fark)}; seçilen modelin bootstrap "
           f"aralığının yarı genişliği {fmt(yari)}. "
           + ("İkisi yaklaşık eşit; seçim istatistik olarak belirleyici değil."
              if abs(fark - yari) < 0.003 else
              "Fark aralığın içinde kaldığı için seçim pratikte belirleyici değil."
              if fark < yari else "Fark aralık yarı genişliğinden büyük.")]
    ayni = sorted((r for r in sonuclar if r["korpus"] == secilen["korpus"]), key=lambda r: r["boyut"])
    r_dizi = [r["morf_r"] for r in ayni]
    if all(a >= b for a, b in zip(r_dizi, r_dizi[1:])):
        out.append("- Sözlük büyüdükçe morfem sınırı duyarlılığı düşüyor ("
                   + " → ".join(fmt(x) for x in r_dizi)
                   + "): sık ekli kelimeler tek parçaya birleşiyor, ek sınırları kayboluyor.")
    en_f1 = max(sonuclar, key=lambda r: r["morf_f1"])
    out.append(f"- Morfem sınırı F1'i en yüksek yapılandırma: {en_f1['korpus']} / {en_f1['boyut']} "
               f"({fmt(en_f1['morf_f1'])}). BPE sıklığa göre birleştirir, ek sınırını bilmez.")
    return out


def _rapor(sonuclar: list[dict], secilen: dict) -> None:
    s = ["# Tokenizer (BPE)", "",
         "Kelime sonu işaretli BPE (`src/essoru/bpe.py`), sıfırdan yazıldı. Bütün sayılar `run_all.py` tarafından ölçülür.", "",
         "Seçim kuralı (önceden yazıldı): val'de TF-IDF BPE kosinüsünün ROC-AUC'si en yüksek olan; "
         "0,005 içinde kalanlarda morfem sınırı F1'i yüksek olan.", "",
         "## Karşılaştırma", ""]
    satir = []
    for r in sorted(sonuclar, key=lambda r: (r["korpus"], r["boyut"])):
        isaret = " **(seçildi)**" if r["anahtar"] == secilen["anahtar"] else ""
        satir.append([r["korpus"] + isaret, r["boyut"], fmt(r["sure"], 1),
                      fmt(r["morf_p"]), fmt(r["morf_r"]), fmt(r["morf_f1"]), fmt(r["morf_tam"]),
                      fmt(r["parca_kelime"], 2), fmt(r["unk_orani"], 4),
                      aralik(r["val_auc"], r["val_auc_alt"], r["val_auc_ust"]), fmt(r["val_kontrollu_auc"])])
    s.append(md_table(["Korpus", "Sözlük", "Eğitim (sn)", "Sınır P", "Sınır R", "Sınır F1", "Tam doğru",
                       "Parça/kelime (val)", "<unk> oranı", "Val AUC TF-IDF BPE [%95]", "Kontrollü AUC"], satir))
    s += ["", "Sınır P/R/F1: `diagnostics/morfem.tsv` (150 kelime, elle bölünmüş) üzerinde mikro ortalama. "
          "Tam doğru: bütün sınırları birebir tutan kelime oranı.", "", "## Morfem türüne göre sınır F1", ""]
    turler = sorted(secilen["tur_f1"])
    s.append(md_table(["Korpus", "Sözlük"] + turler,
                      [[r["korpus"], r["boyut"]] + [fmt(r["tur_f1"][t]) for t in turler]
                       for r in sorted(sonuclar, key=lambda r: (r["korpus"], r["boyut"]))]))
    s += ["", "## Örnek bölmeler (seçilen tokenizer ile karşılaştırma)", ""]
    ornek_satir = []
    for w in secilen["ornek"]:
        ornek_satir.append([w] + [" ".join(r["ornek"][w]).replace("</w>", "·")
                                  for r in sorted(sonuclar, key=lambda r: (r["korpus"], r["boyut"]))
                                  if r["korpus"] == secilen["korpus"]])
    s.append(md_table(["Kelime"] + [f"{secilen['korpus']} {v}" for v in BOYUTLAR], ornek_satir))
    s += ["", "`·` kelime sonu işaretidir (`</w>`).", "",
          "## Yorum", "",
          f"- Seçilen: **{secilen['korpus']} / {secilen['boyut']}**, val AUC "
          f"{aralik(secilen['val_auc'], secilen['val_auc_alt'], secilen['val_auc_ust'])}.",
          ] + _yorum(sonuclar, secilen) + [""]
    write_report(REPORTS / "tokenizer.md", "\n".join(s))
