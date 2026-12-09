"""Test kümesinde tek seferlik son değerlendirme. reports/test_sonuc.md varsa hiçbir şey yapmaz.

Eşikler val'de seçilmiş değerlerdir; test kümesinde hiçbir ayar yapılmaz.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from essoru.augment import unrelated_negatives  # noqa: E402
from essoru.corpus import pairs  # noqa: E402
from essoru.evaluation import (  # noqa: E402
    best_threshold, consistency_excess, hard_masks, invariance, rate, threshold_metrics,
)
from essoru.metrics import bootstrap_ci, controlled_auc, roc_auc  # noqa: E402
from essoru.paths import PROC, REPORTS, SEED  # noqa: E402
from essoru.pipeline.common import ORTUSME_SINIRLARI  # noqa: E402
from essoru.predictor import load_predictor  # noqa: E402
from essoru.report import aralik, fmt, md_table  # noqa: E402

RAPOR = REPORTS / "test_sonuc.md"


class _Taban:
    def __init__(self, ad, fn):
        self.ad, self.fn = ad, fn

    def score(self, ciftler):
        return np.array([self.fn(a, b) for a, b in ciftler], dtype=float)


def _olc(pu, esik, test, ilgisiz):
    xy = [(c["q1"], c["q2"]) for c in test]
    y = np.array([c["label"] for c in test])
    p = pu.score(xy)
    m = hard_masks(test)
    tm = threshold_metrics(y, p, esik)
    lo, hi = bootstrap_ci(roc_auc, y, p, n=1000, seed=0)
    k, _ = controlled_auc(y, p, m["jaccard"], ORTUSME_SINIRLARI)
    return {"esik": esik, "tm": tm, "auc": roc_auc(y, p), "alt": lo, "ust": hi, "k": k,
            "zf": rate(p[m["zor_farkli"]] <= esik), "za": rate(p[m["zor_ayni"]] > esik),
            "ilg": rate(pu.score(ilgisiz) <= esik), "deg": invariance(pu, test, esik)[0],
            "tut": consistency_excess(pu, test), "tut_ham": _ham_tutarlilik(pu, test)}


def _ham_tutarlilik(pu, test):
    """Puan tavanı kapalıyken tutarlılık aşımı."""
    if not getattr(pu, "tavan", False):
        return consistency_excess(pu, test)
    pu.tavan = False
    try:
        return consistency_excess(pu, test)
    finally:
        pu.tavan = True


ONCEKI = [("önceki seçilen model", "0,724", "0,825", "0,448"), ("önceki TF-IDF BPE", "0,733", "0,812", "–"),
          ("önceki embedding kosinüs", "0,773", "0,854", "–")]


def main() -> int:
    if RAPOR.exists():
        print(f"{RAPOR.name} zaten var; test kümesi ikinci kez kullanılmaz.")
        return 0
    pu = load_predictor()
    k = pu.kaynak
    val = pairs(PROC, "val")
    test = pairs(PROC, "test")
    test_q = sorted({c["q1"] for c in test} | {c["q2"] for c in test})
    ilgisiz = [(a, b) for a, b, _ in unrelated_negatives(test_q, test, 300, SEED)]
    y_val = np.array([c["label"] for c in val])
    satir = []
    yontemler = [_Taban("hepsine 'aynı'", lambda a, b: 1.0), _Taban("TF-IDF kelime", k.tf_kelime.cosine),
                 _Taban("TF-IDF BPE", k.tf_bpe.cosine), _Taban(f"embedding kosinüs ({k.sv_mod})", k.encoder.cosine)]
    sonuc = []
    for t in yontemler:
        esik = best_threshold(y_val, t.score([(c["q1"], c["q2"]) for c in val]))
        sonuc.append((t.ad, _olc(t, esik, test, ilgisiz)))
    sonuc.append((f"**seçilen: {pu.ad}**", _olc(pu, pu.esik, test, ilgisiz)))
    for ad, o in sonuc:
        satir.append([ad, fmt(o["esik"]), aralik(o["tm"]["acc"], o["tm"]["acc_alt"], o["tm"]["acc_ust"]),
                      fmt(o["tm"]["p"]), fmt(o["tm"]["r"]), fmt(o["tm"]["f1"]), aralik(o["auc"], o["alt"], o["ust"]),
                      fmt(o["k"])])
    s = ["# Test kümesinde tek seferlik son değerlendirme", "",
         f"Bu rapor `scripts/final_test.py` tarafından bir kez üretildi. Test: {len(test)} çift "
         f"({int(sum(c['label'] for c in test))} 'aynı'). Eşikler val'de seçildi, testte hiçbir ayar yapılmadı.", "",
         md_table(["Yöntem", "Eşik (val)", "Doğruluk [%95 Wilson]", "P", "R", "F1", "ROC-AUC [%95 bootstrap]",
                   "Kontrollü AUC"], satir), "", "## Zor çiftler ve denetimler", "",
         md_table(["Yöntem", "Zor 'farklı' ret", "Zor 'aynı' kabul", "İlgisiz ret", "Değişmezlik", "Tutarlılık aşımı",
                   "Ham tutarlılık aşımı"],
                  [[ad, f"{fmt(o['zf']['oran'])} (n={o['zf']['n']})", f"{fmt(o['za']['oran'])} (n={o['za']['n']})",
                    f"{fmt(o['ilg']['oran'])} (n={o['ilg']['n']})", fmt(o["deg"]), fmt(o["tut"]), fmt(o["tut_ham"])] for ad, o in sonuc]),
         "", "## Önceki projenin test sonuçları", "",
         "Görev metnindeki önceki sonuçlar başka bir ayrım ve veri temizliğiyle ölçüldü; doğrudan kıyas değil, "
         "yalnızca bağlam içindir.", "",
         md_table(["Yöntem", "Doğruluk", "ROC-AUC", "Zor 'farklı' ret"], [list(x) for x in ONCEKI]),
         "", "## Test kullanıldıktan sonra yapılan değişiklikler", "", "(henüz yok)", ""]
    RAPOR.write_text("\n".join(s), encoding="utf-8", newline="\n")
    print("\n".join(s))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
