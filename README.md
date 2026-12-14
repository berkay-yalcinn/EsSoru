# EşSoru

İki Türkçe sorunun aynı anlamda olup olmadığına karar veren sistem. BPE tokenizer, embedding, sınıflandırıcı ve bütün gradyanlar sıfırdan, yalnızca Python standart kütüphanesi ve NumPy ile yazıldı; önceden eğitilmiş ağırlık kullanılmaz.

## Kurulum

```
pip install -e .
pip install pytest matplotlib gradio pandas
```

`pandas` yalnızca veri indirme/hazırlama dosyalarında (`src/essoru/data.py`, `scripts/download_*.py`, `scripts/prepare_*.py`), `matplotlib` yalnızca grafiklerde, `gradio` yalnızca demoda kullanılır. Yasak kütüphane denetimi: `python tools/check_forbidden_imports.py`.

## Tek komutla zincir

```
python scripts/run_all.py --dry-run     # adımları listeler
python scripts/run_all.py               # indirme → hazırlama → tokenizer → embedding → soru vektörü → sınıflandırıcı → hız → aktif öğrenme
python scripts/run_all.py --test-kumesini-kullan   # yalnızca en sonda, bir kez
```

Test adımı bayrak verilmezse atlanır; `reports/test_sonuc.md` varsa `scripts/final_test.py` hiç çalışmaz.

### Ölçülen adım süreleri (sn)

Tek makinede ölçüldü (Windows 11, NumPy tek iş parçacığı, ızgaralar süreç havuzuyla paralel). "Temiz": `artifacts/` boş, ham veri önceden indirilmiş. "Önbellekli": ikinci çalıştırma.

| Adım | Temiz | Önbellekli |
|---|---|---|
| indir (SHA-256 doğrulama) | 0,8 | 0,8 |
| hazirla | 12,8 | 12,8 |
| tokenizer | 37,2 | 0,5 |
| embedding | 418,7 | 4,0 |
| soru_vektoru | 2,8 | 2,8 |
| siniflandirici (72 aday, ek geliştirmeler, raporlar, hata analizi) | 51,7 | 53,0 |
| aktif (aday listesi) | 24,9 | 25,3 |
| hiz | 1,2 | 1,2 |
| **toplam** | **550,0** | **100,3** |

Aynı makinede bir önceki temiz çalıştırma 851 sn sürdü (bütün adımlar ~1,6 kat yavaştı; makinenin o anki yükü). Bu yüzden 15 dakikalık bütçe karşılanıyor ama pay geniş değil. İki temiz çalıştırma bit düzeyinde aynı seçimleri ve raporları üretti; yalnızca süre sütunları değişti.

Hiç indirilmemiş bir makinede indirme süresi bağlantı hızına göre eklenir (ham dosyalar toplam ~145 MB). Güncel değerler `reports/hiz.md` içinde.

## Demo

```
python -m essoru.demo
```

Görünüm `essoru-demo` projesindeki tasarımdan alındı (logo, renkler). Hesapların hepsi bu projenin seçilen modeliyle yapılır. Arayüz iki soruyu beş adımda karşılaştırır:
1. Kelimelerin BPE birleştirme adımları.
2. Kelime ve soru vektörleri.
3. Ortak parça (TF-IDF BPE) ve kelime anlamı (embedding) benzerlikleri.
4. Anlam benzerliği yüzdesi, karar ve gerekçeler.
5. Yorum.

20 hazır örnek var: 10'u üniversite sorusu, 10'u okul dışı konulardan (hava, banka, sağlık, seyahat…). Her onluğun yarısı aynı, yarısı farklı anlamda; model hepsinde doğru tarafta. Model üniversite soruları üzerinde eğitildiği için okul dışı konularda "aynı" demeye daha yatkındır.

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/berkay-yalcinn/EsSoru/blob/main/notebooks/essoru_colab.ipynb)

Colab: `notebooks/essoru_colab.ipynb` yalnızca demoyu açar; eğitim yapılmaz. İki hücreden oluşur: kurulum ve başlatma (yaklaşık 1 dakika). Eğitilmiş model ve demonun kullandığı eğitim soruları, GitHub Release `model-v1` içindeki `demo_paketi.tar.gz` dosyasından indirilir ve SHA-256 ile doğrulanır. Eğitim soruları TurkQP'den gelir; TurkQP'nin kaynağında lisans belirtilmemiştir. Modeli sıfırdan üretmek için `python scripts/run_all.py` kullanılır.

## Sonuçlar (val)

| Yöntem | Doğruluk | ROC-AUC |
|---|---|---|
| TF-IDF kelime | 0,860 | 0,894 |
| TF-IDF BPE | 0,904 | 0,944 |
| embedding kosinüs | 0,848 | 0,914 |
| ızgarada seçilen: MLP, temel özellikler, 4 artırma | 0,886 | 0,936 |
| **son sistem: + kök bulucu, sayı ve ikame** | **0,898** | **0,948** |

Son sistem bütün kabul sınırlarını geçiyor. Ayrıntılar ve bilinen zayıflıklar `reports/degerlendirme.md` içinde: yüksek örtüşme diliminde zayıf, zor 'farklı' ret 0 (n=7). Eşikler val'de seçildiği için val doğrulukları iyimserdir. TF-IDF BPE ile son sistemin AUC aralıkları örtüşüyor. Tohumlar arası AUC sapması 0,008'dir (`reports/tohum.md`).

## Test kümesi (bir kez kullanıldı)

| Yöntem | Doğruluk [%95] | ROC-AUC [%95] |
|---|---|---|
| TF-IDF BPE | 0,770 [0,722–0,811] | 0,851 [0,811–0,887] |
| embedding kosinüs | 0,790 [0,744–0,830] | 0,903 [0,872–0,932] |
| **son sistem** | **0,787 [0,741–0,827]** | **0,883 [0,845–0,917]** |

Val'den teste belirgin düşüş var ve testte en yüksek AUC embedding kosinüste. Yorum ve zor çift ölçüleri `reports/test_sonuc.md` içinde. Test sonrasında hiçbir değişiklik yapılmadı.

## Deneyler (zincirin dışında)

```
python scripts/exp_tohum.py        # tohum varyansı (~3 dk)
python scripts/exp_hizalama.py     # kelime hizalamalı model (~20 sn)
```

## Raporlar

`reports/` altında: `veri.md`, `tokenizer.md`, `embedding.md`, `soru_vektoru.md`, `tfidf.md`, `mlp_secimi.md`, `ekler.md`, `degerlendirme.md`, `ablation.md`, `hata_analizi.md`, `tohum.md`, `hizalama.md`, `hiz.md`, `aktif_ogrenme/`; haftalık ilerleme `reports/ilerleme/`. Seçim kuralı ve sonradan yapılan değişiklikler `docs/secim_kurali.md`; iş listesi `docs/is_listesi.md`.

## Veri

TurkQP (çift etiketleri), TQP / TaPaCo ve Leipzig (yalnızca ham metin, embedding ve tokenizer korpusu), KeNet (yalnızca yerel). Sürümler ve SHA-256 değerleri `src/essoru/data.py` ve `reports/veri.md` içinde. `data/` ve `artifacts/` depoya girmez.

Tanı setleri (`diagnostics/`) Claude tarafından elle yazıldı; eğitimde kullanılmaz, rolleri `docs/secim_kurali.md` içinde sabit.
