"""Bütün zinciri tek komutla çalıştırır: indirme → hazırlama → tokenizer → embedding → soru vektörü →
sınıflandırıcı ve raporlar → hız → test (yalnızca bir kez).

Kullanım: python scripts/run_all.py [--dry-run] [--baslangic ADIM] [--bitis ADIM]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "scripts"))


def _indir():
    import download_data
    download_data.main()


def _hazirla():
    import prepare_data
    prepare_data.main()


def _tokenizer():
    from essoru.pipeline import tokenizer_step
    tokenizer_step.run()


def _embedding():
    from essoru.pipeline import embedding_step
    embedding_step.run()


def _soru_vektoru():
    from essoru.pipeline import sentvec_step
    sentvec_step.run()


def _siniflandirici():
    from essoru.pipeline import report_step
    report_step.run()


def _hiz():
    from essoru.pipeline import speed_step
    speed_step.run()


def _aktif():
    from essoru.pipeline import active_step
    active_step.run()


TEST_BAYRAGI = False


def _test():
    import final_test
    if not final_test.RAPOR.exists() and not TEST_BAYRAGI:
        print("test adımı atlandı: test kümesi yalnızca --test-kumesini-kullan bayrağıyla, bir kez kullanılır.")
        return
    final_test.main()


ADIMLAR = [
    ("indir", "Ham veriyi sabit sürümle indir, SHA-256 doğrula", _indir),
    ("hazirla", "Temizle, grup bazlı böl, sızıntı tablosu ve veri raporu", _hazirla),
    ("tokenizer", "BPE: 3 korpus × 3 sözlük boyutu, morfem ölçümü, val ile seçim", _tokenizer),
    ("embedding", "Skip-gram ızgarası ve korpus kolları, val ile seçim, analiz", _embedding),
    ("soru_vektoru", "Soru vektörü seçenekleri ve TF-IDF kıyasları", _soru_vektoru),
    ("siniflandirici", "Aday ızgarası, sınırlar, seçim, ek geliştirmeler, değerlendirme ve ablation", _siniflandirici),
    ("aktif", "Aktif öğrenme aday listesi (etiketleme ekipte)", _aktif),
    ("hiz", "Çıkarım hızı ve adım süreleri raporu", _hiz),
    ("test", "Test kümesinde tek seferlik son değerlendirme (rapor varsa çalışmaz)", _test),
]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="adımları listele, çalıştırma")
    ap.add_argument("--baslangic", default=ADIMLAR[0][0])
    ap.add_argument("--bitis", default=ADIMLAR[-1][0])
    ap.add_argument("--test-kumesini-kullan", action="store_true",
                    help="test raporu yoksa test kümesini bir kez kullan (yalnızca en sonda)")
    a = ap.parse_args()
    global TEST_BAYRAGI
    TEST_BAYRAGI = a.test_kumesini_kullan
    adlar = [x[0] for x in ADIMLAR]
    secili = ADIMLAR[adlar.index(a.baslangic): adlar.index(a.bitis) + 1]
    if a.dry_run:
        for i, (ad, aciklama, _) in enumerate(secili, 1):
            print(f"{i}. {ad:15s} {aciklama}")
        return 0
    sure_yolu = KOK / "artifacts" / "sureler.json"
    sure_yolu.parent.mkdir(parents=True, exist_ok=True)
    sureler = json.loads(sure_yolu.read_text(encoding="utf-8")) if sure_yolu.exists() else {}
    # Embedding önbelleği yoksa bu çalıştırma temiz sayılır ve süreleri ayrıca saklanır.
    temiz = not (KOK / "artifacts" / "emb").exists() and len(secili) == len(ADIMLAR)
    toplam = time.perf_counter()
    for ad, aciklama, fn in secili:
        print(f"\n=== {ad}: {aciklama}", flush=True)
        t = time.perf_counter()
        fn()
        sureler[ad] = time.perf_counter() - t
        sure_yolu.write_text(json.dumps(sureler, ensure_ascii=False, indent=1), encoding="utf-8")
        if temiz:
            (KOK / "artifacts" / "sureler_temiz.json").write_text(
                json.dumps(sureler, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"=== {ad} bitti: {sureler[ad]:.1f} sn", flush=True)
    print(f"\nToplam: {time.perf_counter() - toplam:.1f} sn")
    return 0


if __name__ == "__main__":
    sys.exit(main())
