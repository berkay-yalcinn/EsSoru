"""Embedding adımı: iki aşamalı ayar ızgarası, val ile seçim ve analiz."""

import json
import shutil
import time

import numpy as np

from essoru.analysis import load_word_sim, pca_2d, word_sim_spearman
from essoru.bpe import BPE
from essoru.corpus import build_corpus, pairs
from essoru.embedding import SubwordEmbedding
from essoru.paths import ART, DIAG, FIGS, PROC, REPORTS
from essoru.pipeline.common import (
    config_hash, jaccard, log, paralel, score_report, secim_yaz, write_report,
)
from essoru.plots import dot_plot, line_plot, scatter_2d
from essoru.report import aralik, fmt, md_table
from essoru.sentvec import SentenceEncoder
from essoru.text import words

# Önceki denemede seçilen ayar taban alınır.
# Önceki denemenin seçimi taban alınır; öğrenme oranı toplu içi tekrar ortalamasına göre yükseltildi.
TABAN = {"korpus": "soru", "alan_tekrar": 1, "dim": 100, "window": 4, "negatives": 10, "epochs": 8,
         "lr": 1.0, "subsample": 1e-4, "subword": "ngram", "min_count": 2, "buckets": 100_000,
         "leipzig_n": 15_000, "tapaco_n": 50_000, "tekrar": "ortalama", "seed": 42}
OLCUT = "val_kontrollu_auc"


def asama1() -> list[dict]:
    """Soru korpusunda 2x2x2x2 ızgara (alt parça, alt örnekleme, pencere, öğrenme oranı) ve taban ayarla korpus kolları."""
    out = []
    for sw in ("ngram", "ngram+bpe"):
        for ss in (1e-4, 1e-3):
            for w in (2, 4):
                for lr in (0.25, 1.0):
                    out.append({**TABAN, "subword": sw, "subsample": ss, "window": w, "lr": lr})
    out += [{**TABAN, "korpus": "soru+tapaco"}, {**TABAN, "korpus": "soru+leipzig"}]
    return out


def egitilmemis() -> dict:
    """Kıyas: hiç eğitilmemiş (0 dönem) harf n-gramı vektörleri; seçime girmez."""
    return {**TABAN, "epochs": 0}


def _bpe():
    return BPE.load(ART / "bpe.json")


def _val_puan(emb) -> dict:
    vp = pairs(PROC, "val")
    enc = SentenceEncoder(emb, "ortalama")
    y = [p["label"] for p in vp]
    s = [enc.cosine(p["q1"], p["q2"]) for p in vp]
    o = [jaccard(p["n1"], p["n2"]) for p in vp]
    return score_report(y, s, o)


def _calistir(cfg: dict) -> dict:
    anahtar = config_hash(cfg)
    klasor = ART / "emb"
    klasor.mkdir(parents=True, exist_ok=True)
    sonuc_yolu = klasor / f"{anahtar}.json"
    if sonuc_yolu.exists():
        return json.loads(sonuc_yolu.read_text(encoding="utf-8"))
    korpus = build_corpus(PROC, cfg["korpus"], alan_tekrar=cfg["alan_tekrar"], leipzig_n=cfg["leipzig_n"],
                          seed=cfg["seed"], tapaco_n=cfg["tapaco_n"])
    cumleler = [words(c) for c in korpus]
    bpe = _bpe() if "bpe" in cfg["subword"] else None
    m = SubwordEmbedding(dim=cfg["dim"], window=cfg["window"], negatives=cfg["negatives"], epochs=cfg["epochs"],
                         lr=cfg["lr"], subsample=cfg["subsample"], min_count=cfg["min_count"],
                         buckets=cfg["buckets"], subword=cfg["subword"], bpe=bpe, seed=cfg["seed"],
                         tekrar=cfg["tekrar"])
    t = time.perf_counter()
    gecmis = m.fit(cumleler)
    sure = time.perf_counter() - t
    m.save(klasor / f"{anahtar}_model")
    rap = _val_puan(m)
    sonuc = {"cfg": cfg, "anahtar": anahtar, "sure": sure, "kayip": gecmis, "sozluk": len(m.words),
             "token": int(sum(len(c) for c in cumleler)), "val_auc": rap["auc"], "val_auc_alt": rap["auc_alt"],
             "val_auc_ust": rap["auc_ust"], "val_kontrollu_auc": rap["kontrollu_auc"]}
    sonuc_yolu.write_text(json.dumps(sonuc, ensure_ascii=False), encoding="utf-8")
    return sonuc


def maliyet(r: dict) -> int:
    """Hesap maliyeti göstergesi: token × dönem (paralel çekişmede duvar saati güvenilmez)."""
    return r["token"] * r["cfg"]["epochs"]


def sec(sonuclar: list[dict]) -> dict:
    """Kural (değişiklik kaydı 1–2): en yüksek val kontrollü AUC; 0,005 içinde kalanlarda hesap maliyeti düşük olan."""
    sonuclar = [r for r in sonuclar if r["cfg"]["epochs"] > 0]
    en = max(r[OLCUT] for r in sonuclar)
    return min((r for r in sonuclar if r[OLCUT] >= en - 0.005), key=lambda r: (maliyet(r), -r[OLCUT]))


def _fark(cfg: dict) -> str:
    """Yapılandırmanın tabandan farkını kısa metinle yazar."""
    parca = []
    for k in ("korpus", "subword", "subsample", "window", "lr", "dim", "epochs"):
        if cfg[k] != TABAN[k]:
            parca.append(f"{k}={cfg[k]}")
    return ", ".join(parca) or "taban"


def run() -> dict:
    s1 = asama1() + [egitilmemis()]
    log(f"embedding: {len(s1)} yapılandırma paralel")
    r1 = paralel(_calistir, s1)
    r2 = []
    secilen = en1 = sec(r1)
    shutil.copy(ART / "emb" / f"{secilen['anahtar']}_model.npz", ART / "embedding.npz")
    secim_yaz("embedding", {"cfg": secilen["cfg"], "anahtar": secilen["anahtar"], "val_auc": secilen["val_auc"],
                            "val_kontrollu_auc": secilen["val_kontrollu_auc"]})
    log(f"embedding: seçilen {_fark(secilen['cfg'])} (val kontrollü AUC {secilen[OLCUT]:.3f}, AUC {secilen['val_auc']:.3f})")
    _rapor(r1, r2, en1, secilen)
    return secilen


ORNEK_KELIMELER = ["burs", "yurt", "kütüphane", "sınav", "ücret", "başvuru", "nerede", "kaçta", "hoca",
                   "erasmus", "staj", "mezuniyet"]
SOZ_DISI = ["burslarımızdan", "kütüphanecilerimiz", "başvurulabilecek"]
PCA_GRUPLARI = {
    "burs/ücret": ["burs", "burslar", "ücret", "harç", "indirim", "ödeme", "taksit", "para"],
    "konaklama": ["yurt", "yurtlar", "konaklama", "oda", "barınma", "ev"],
    "sınav/ders": ["sınav", "final", "vize", "ders", "not", "kredi", "transkript"],
    "soru kalıbı": ["nerede", "nereye", "nasıl", "neden", "kim", "kaç", "hangi", "zaman"],
    "yer": ["kütüphane", "yemekhane", "kampüs", "ofis", "fakülte", "bina"],
}


def _tablo(rs, secilen) -> str:
    satir = []
    for r in sorted(rs, key=lambda r: -r[OLCUT]):
        isaret = " **(seçildi)**" if r["anahtar"] == secilen["anahtar"] else ""
        ad = "eğitilmemiş (0 dönem, kıyas)" if r["cfg"]["epochs"] == 0 else _fark(r["cfg"])
        satir.append([ad + isaret, fmt(r["token"]), fmt(r["sure"], 1),
                      fmt(r["kayip"][-1]) if r["kayip"] else "–", fmt(r[OLCUT]),
                      aralik(r["val_auc"], r["val_auc_alt"], r["val_auc_ust"])])
    return md_table(["Tabandan fark", "Token", "Eğitim (sn)", "Son kayıp", "Val kontrollü AUC",
                     "Val AUC [%95]"], satir)


def _kos(a, b) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _rapor(r1, r2, en1, secilen) -> None:
    emb = SubwordEmbedding.load(ART / "embedding.npz")
    soru = [r for r in r1 if r["cfg"]["korpus"] == "soru" and r["cfg"]["epochs"] > 0]
    egitilmemis_r = next(r for r in r1 if r["cfg"]["epochs"] == 0)
    s = ["# Embedding", "",
         "Alt parçalı skip-gram + negatif örnekleme (`src/essoru/embedding.py`), NumPy ile elle gradyan, float32. "
         "Kelime vektörü: kelime kimliği + harf 3–5 n-gramları (100 bin FNV-1a kovası) + isteğe bağlı BPE "
         "parçalarının ortalaması. Mini-batch (512 çift); bir satır toplu içinde k kez geçerse gradyanı k'ya bölünür.", "",
         "Seçim ölçütü: val'de soru vektörü (ortalama) kosinüsünün **örtüşmeye göre kontrollü** ROC-AUC'si; 0,005 "
         "içinde kalanlarda eğitim süresi kısa olan. Ölçüt sonuçlar görüldükten sonra düz AUC'den değiştirildi; "
         "gerekçe `docs/secim_kurali.md` değişiklik kaydı 1'de.", "",
         "Taban: boyut 100, pencere 4, 10 negatif, 8 dönem, lr 1,0, alt örnekleme 1e-4, harf n-gramı, soru korpusu "
         "(TurkQP train soruları + TQP).", "",
         "Eşitlikte (0,005 içinde) hesap maliyeti (token × dönem) düşük olan seçilir; korpus kolları da seçime girer "
         "(değişiklik kaydı 2).", "",
         "## Izgara: soru korpusunda 16 yapılandırma, iki korpus kolu ve eğitilmemiş kıyas", "", _tablo(r1, secilen), "",
         "Eğitilmemiş satır: kayıp hiç düşmeden, yalnızca rastgele başlatılmış harf n-gramı vektörlerinin ortalaması. "
         f"Düz val AUC'si {fmt(egitilmemis_r['val_auc'])}, kontrollü AUC'si {fmt(egitilmemis_r[OLCUT])}. "
         "Eğitimin katkısı bu satırla kıyaslanarak okunmalı.", ""]
    for ad, n in (("soru+tapaco", "TaPaCo'dan 50 bin cümle"), ("soru+leipzig", "Leipzig'den 15 bin cümle")):
        kol = next(r for r in r1 if r["cfg"]["korpus"] == ad)
        taban = next(r for r in soru if config_hash({**r["cfg"]}) == config_hash({**kol["cfg"], "korpus": "soru"}))
        d = kol[OLCUT] - taban[OLCUT]
        s.append(f"- {ad} ({n}, taban ayar): kontrollü AUC farkı {fmt(d)}, düz AUC farkı "
                 f"{fmt(kol['val_auc'] - taban['val_auc'])}, eğitim {fmt(kol['sure'], 0)} sn "
                 f"(soru korpusu {fmt(taban['sure'], 0)} sn).")
    s.append("")
    hepsi = sorted([r for r in r1 + r2 if r["cfg"]["epochs"] > 0], key=lambda r: r[OLCUT])
    dot_plot([_fark(r["cfg"]) for r in hepsi], [r[OLCUT] for r in hepsi], FIGS / "embedding_izgara.svg",
             "Embedding ızgarası: val kontrollü ROC-AUC", "kontrollü ROC-AUC", cizgi=egitilmemis_r[OLCUT])
    line_plot({_fark(r["cfg"]): r["kayip"] for r in soru[:8]}, FIGS / "embedding_kayip.svg",
              "Dönem başına ortalama kayıp (aşama 1'in ilk 8 yapılandırması)", "dönem", "kayıp")
    s += ["![ızgara](grafikler/embedding_izgara.svg)", "",
          "Kırmızı kesikli çizgi: eğitilmemiş vektörlerin kontrollü AUC'si.", "",
          f"Seçilen: **{_fark(secilen['cfg'])}**, kontrollü AUC {fmt(secilen[OLCUT])}, düz AUC "
          f"{aralik(secilen['val_auc'], secilen['val_auc_alt'], secilen['val_auc_ust'])}, sözlük "
          f"{fmt(secilen['sozluk'])} kelime.", "", "![kayıp](grafikler/embedding_kayip.svg)", ""]
    M = emb.vocab_matrix()
    r = np.random.default_rng(0)
    i = r.integers(0, len(M), (3000, 2))
    s += [f"Sözlükteki rastgele 3.000 kelime çiftinin ortalama kosinüsü: {fmt(float((M[i[:, 0]] * M[i[:, 1]]).sum(1).mean()))} "
          "(ortak yön göstergesi; 1'e yakınsa vektörler tek yöne çökmüş demektir).", "",
          "## En yakın komşular (seçilen model)", ""]
    satir = [[w, ", ".join(f"{k} ({fmt(c, 2)})" for k, c in emb.most_similar(w, 6)),
              "sözlükte" if w in emb.w2i else "sözlük dışı"] for w in ORNEK_KELIMELER]
    s.append(md_table(["Kelime", "En yakın 6 kelime (kosinüs)", "Durum"], satir))
    s += ["", "Sözlük dışı kelimeler (yalnızca alt parçalarla):", ""]
    satir = [[w, ", ".join(f"{k} ({fmt(c, 2)})" for k, c in emb.most_similar(w, 5))] for w in SOZ_DISI]
    s.append(md_table(["Kelime", "En yakın 5 kelime"], satir))
    ciftler = load_word_sim(DIAG / "kelime_benzerlik.tsv")
    rho, n = word_sim_spearman(emb, ciftler)
    s += ["", "## Kelime benzerlik seti (Spearman)", "",
          f"`diagnostics/kelime_benzerlik.tsv` ({len(ciftler)} çift, elle puanlandı, yalnızca rapor): "
          f"Spearman ρ = {fmt(rho)} ({n} çift kapsandı).", ""]
    turler = sorted({c[3] for c in ciftler})
    ort = {}
    satir = []
    for t in turler:
        cos = [_kos(emb.word_vector(a), emb.word_vector(b)) for a, b, _, tt in ciftler if tt == t]
        ort[t] = float(np.mean(cos))
        satir.append([t, len(cos), fmt(ort[t])])
    s.append(md_table(["Tür", "Çift", "Ortalama kosinüs"], satir))
    if "zit" in ort and "es_anlam" in ort:
        s += ["", f"Zıt anlamlı çiftlerin ortalama kosinüsü {fmt(ort['zit'])}, eş anlamlılarınki {fmt(ort['es_anlam'])}, "
              f"ilgisizlerinki {fmt(ort.get('ilgisiz', float('nan')))}. "
              + ("Zıtlar ilgisizlerden daha benzer görünüyor: embedding zıtlığı ayırt etmiyor (dağılımsal yöntemin "
                 "bilinen sınırı); fark özelliklerinde KeNet gerekçesi budur."
                 if ort["zit"] > ort.get("ilgisiz", 1.0) else "Zıtlar ilgisizlerden daha az benzer görünüyor.")]
    kelimeler, gruplar, vek = [], [], []
    for g, ws in PCA_GRUPLARI.items():
        for w in ws:
            v = emb.word_vector(w)
            if v is not None:
                kelimeler.append(w)
                gruplar.append(g)
                vek.append(v)
    Y, oran = pca_2d(np.stack(vek))
    scatter_2d(Y, kelimeler, gruplar, FIGS / "embedding_pca.svg",
               f"PCA (ilk iki bileşen: {fmt(oran[0])} + {fmt(oran[1])} varyans)")
    s += ["", "## PCA", "", "![pca](grafikler/embedding_pca.svg)", ""]
    write_report(REPORTS / "embedding.md", "\n".join(s))
