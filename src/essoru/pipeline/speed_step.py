"""Hız raporu: zincir adım süreleri ve çıkarım hızı."""

import json
import time

import numpy as np

from essoru.corpus import pairs, turkqp_questions
from essoru.paths import ART, PROC, REPORTS
from essoru.pipeline.common import write_report
from essoru.predictor import load_predictor
from essoru.report import fmt, md_table
from essoru.text import words


def _olc(fn, tekrar=1):
    t = time.perf_counter()
    for _ in range(tekrar):
        fn()
    return (time.perf_counter() - t) / tekrar


def run() -> None:
    t = time.perf_counter()
    pu = load_predictor()
    yukleme = time.perf_counter() - t
    val = [(c["q1"], c["q2"]) for c in pairs(PROC, "val")]
    soguk = _olc(lambda: pu.score(val))
    sicak = _olc(lambda: pu.score(val), 5)
    sorular = turkqp_questions(PROC, "val")
    r = np.random.default_rng(0)
    yeni = [(f"{sorular[i]} acaba", f"{sorular[j]} lütfen") for i, j in r.integers(0, len(sorular), (100, 2))]
    tek = _olc(lambda: [pu.score([c]) for c in yeni]) / len(yeni)
    kelimeler = [w for q in sorular for w in words(q)]
    bpe = pu.kaynak.bpe
    bpe._onbellek = {}
    bpe_s = _olc(lambda: [bpe.encode_word(w) for w in kelimeler])
    emb = pu.kaynak.emb
    emb_s = _olc(lambda: [emb.word_vector(w) for w in kelimeler])
    yakin = _olc(lambda: emb.most_similar("burs", 10), 20)
    sure_yolu = ART / "sureler.json"
    sureler = json.loads(sure_yolu.read_text(encoding="utf-8")) if sure_yolu.exists() else {}
    s = ["# Hız", "", "Tek makinede, NumPy tek iş parçacığıyla ölçüldü (paralel adımlar süreç havuzu kullanır).", "",
         "## Çıkarım", "",
         md_table(["Ölçüm", "Değer"], [
             ["model ve kaynakların yüklenmesi", f"{fmt(yukleme, 2)} sn"],
             [f"val çiftleri, soğuk önbellek ({len(val)} çift)", f"{fmt(soguk, 2)} sn ({fmt(int(len(val) / soguk))} çift/sn)"],
             ["val çiftleri, sıcak önbellek", f"{fmt(sicak * 1000, 1)} ms"],
             ["yeni tek çift (iki yeni soru)", f"{fmt(tek * 1000, 1)} ms"],
             [f"BPE kodlama ({len(kelimeler)} kelime, önbelleksiz)", f"{fmt(int(len(kelimeler) / bpe_s))} kelime/sn"],
             [f"kelime vektörü ({len(kelimeler)} kelime)", f"{fmt(int(len(kelimeler) / emb_s))} kelime/sn"],
             ["en yakın 10 komşu (tek kelime)", f"{fmt(yakin * 1000, 1)} ms"],
         ]), ""]
    temiz_yolu = ART / "sureler_temiz.json"
    temiz = json.loads(temiz_yolu.read_text(encoding="utf-8")) if temiz_yolu.exists() else {}
    if sureler:
        adlar = list(dict.fromkeys(list(temiz) + list(sureler)))

        def h(d, k):
            return fmt(d[k], 1) if k in d else "–"

        s += ["## Zincir adım süreleri (`run_all.py`)", "",
              "Temiz: `artifacts/` boşken (ham veri indirilmiş). Önbellekli: son çalıştırma. Hiç indirilmemiş "
              "makinede indirme süresi bağlantıya göre eklenir.", "",
              md_table(["Adım", "Temiz (sn)", "Önbellekli (sn)"], [[k, h(temiz, k), h(sureler, k)] for k in adlar]
                       + [["toplam", fmt(sum(temiz.values()), 1) if temiz else "–",
                           fmt(sum(sureler.values()), 1)]]), "",
              "Önbellek: tokenizer ve embedding yapılandırmaları `artifacts/bpe`, `artifacts/emb` altında "
              "yapılandırma özetine göre saklanır; ikinci çalıştırmada yeniden eğitilmez.", ""]
    write_report(REPORTS / "hiz.md", "\n".join(s))
