"""Aktif öğrenme: ekibin etiketlemesi için train sorularından en belirsiz etiketsiz çiftler.

Val ve test sorularına dokunulmaz. Etiketleme ekipte yapılır; bu adım yalnızca aday listesi üretir.
"""

import csv
import itertools
from collections import Counter

import numpy as np

from essoru.corpus import pairs
from essoru.features import content_words
from essoru.paths import PROC, REPORTS
from essoru.pipeline.common import log, write_report
from essoru.predictor import load_predictor
from essoru.report import fmt, md_table
from essoru.text import normalize

ADAY_SAYISI = 150
SORU_BASINA = 2


def havuz(train: list[dict]) -> list[tuple[str, str]]:
    """Aynı gruptaki ya da ortak içerik kelimesi olan, etiketlenmemiş train soru çiftleri."""
    etiketli = {frozenset((normalize(c["q1"]), normalize(c["q2"]))) for c in train}
    grup: dict[str, set[str]] = {}
    for c in train:
        grup.setdefault(c["grup"], set()).update((c["q1"], c["q2"]))
    sorular = sorted({q for g in grup.values() for q in g})
    soru_grup = {q: g for g, qs in grup.items() for q in qs}
    out = set()
    for a, b in itertools.combinations(sorular, 2):
        na, nb = normalize(a), normalize(b)
        if na == nb or frozenset((na, nb)) in etiketli:
            continue
        if soru_grup[a] == soru_grup[b] or content_words(a) & content_words(b):
            out.add((a, b))
    return sorted(out)


def secim(ciftler, p, esik, n=ADAY_SAYISI, soru_basina=SORU_BASINA) -> list[int]:
    """Eşiğe en yakın puanlılardan başlayarak her soruyu en çok iki kez kullanan çeşitli seçim."""
    sira = np.argsort(np.abs(p - esik), kind="stable")
    sayac: Counter = Counter()
    out = []
    for i in sira:
        a, b = ciftler[i]
        if sayac[a] >= soru_basina or sayac[b] >= soru_basina:
            continue
        out.append(int(i))
        sayac[a] += 1
        sayac[b] += 1
        if len(out) == n:
            break
    return out


def run() -> dict:
    pu = load_predictor()
    train = pairs(PROC, "train")
    ciftler = havuz(train)
    p = pu.score(ciftler)
    sec = secim(ciftler, p, pu.esik)
    klasor = REPORTS / "aktif_ogrenme"
    klasor.mkdir(parents=True, exist_ok=True)
    with open(klasor / "adaylar.tsv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["q1", "q2", "puan", "esige_uzaklik", "etiket"])
        for i in sec:
            w.writerow([ciftler[i][0], ciftler[i][1], f"{p[i]:.4f}", f"{abs(p[i] - pu.esik):.4f}", ""])
    s = ["# Aktif öğrenme aday listesi", "",
         f"Havuz: aynı gruptaki ya da ortak içerik kelimesi olan, etiketlenmemiş train soru çiftleri "
         f"({fmt(len(ciftler))} çift). Val ve test sorularına dokunulmadı. Son model ({pu.ad}) her çifti "
         f"puanladı; eşiğe ({fmt(pu.esik)}) en yakın olanlardan başlayıp her soruyu en çok {SORU_BASINA} kez "
         f"kullanarak {len(sec)} aday seçildi: `reports/aktif_ogrenme/adaylar.tsv`.", "",
         "**Etiketleme ekipte yapılacak**; `etiket` sütunu boş bırakıldı (1 = aynı, 0 = farklı). Etiketlenen "
         "çiftler train'e eklenirse zincir yeniden çalıştırılmalı ve değişiklik `docs/secim_kurali.md` "
         "içinde belgelenmelidir.", "",
         "## Havuzun puan dağılımı", "",
         md_table(["Puan dilimi", "Çift"],
                  [[f"{fmt(a, 1)}–{fmt(a + 0.1, 1)}", int(((p >= a) & (p < a + 0.1 + (a >= 0.9))).sum())]
                   for a in np.round(np.arange(0, 1, 0.1), 1)]), "",
         "## İlk 15 aday", "",
         md_table(["Soru A", "Soru B", "Puan"], [[ciftler[i][0], ciftler[i][1], fmt(p[i])] for i in sec[:15]])]
    write_report(klasor / "README.md", "\n".join(s))
    log(f"aktif öğrenme: havuz {len(ciftler)}, aday {len(sec)}")
    return {"havuz": len(ciftler), "aday": len(sec)}
