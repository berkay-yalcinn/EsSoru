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
python scripts/run_all.py               # indirme → hazırlama → tokenizer → embedding → soru vektörü → sınıflandırıcı → hız
python scripts/run_all.py --test-kumesini-kullan   # yalnızca en sonda, bir kez
```

Test adımı bayrak verilmezse atlanır; `reports/test_sonuc.md` varsa `scripts/final_test.py` hiç çalışmaz.

### Ölçülen adım süreleri (sn)

Tek makinede ölçüldü (Windows 11, NumPy tek iş parçacığı, ızgaralar süreç havuzuyla paralel). "Temiz": `artifacts/` boş, ham veri önceden indirilmiş. "Önbellekli": ikinci çalıştırma.

| Adım | Temiz | Önbellekli |
|---|---|---|
| indir (SHA-256 doğrulama) | 1,3 | 0,9 |
| hazirla | 11,8 | 11,7 |
| tokenizer | 39,3 | 0,6 |
| embedding | 421,6 | 4,1 |
| soru_vektoru | 2,8 | 2,8 |
| siniflandirici (72 aday + raporlar) | 38,1 | 39,1 |
| hiz | 1,0 | 1,1 |
| **toplam** | **515,9** | **60,2** |

Hiç indirilmemiş bir makinede indirme süresi bağlantı hızına göre eklenir (ham dosyalar toplam ~145 MB). Güncel değerler `reports/hiz.md` içinde.

## Demo

```
python -m essoru.demo
```

İki sekme: soru çifti (karar, olasılık, yalnızca bir soruda geçen içerik kelimeleri, puanı en çok düşüren/artıran özellikler, kısa girdi uyarısı) ve kelime (BPE parçaları, en yakın 10 kelime, sözlük dışı kelimeler için alt parçalardan vektör).

## Sonuçlar (val; test henüz kullanılmadı)

| Yöntem | Doğruluk | ROC-AUC |
|---|---|---|
| TF-IDF kelime | 0,860 | 0,894 |
| TF-IDF BPE | 0,904 | 0,944 |
| embedding kosinüs | 0,848 | 0,914 |
| **seçilen: MLP, temel özellikler, 4 artırma** | **0,886** | **0,936** |

Seçilen model bütün kabul sınırlarını geçiyor; ayrıntı ve bilinen zayıflıklar `reports/degerlendirme.md` içinde. Eşikler val'de seçildiği için val doğrulukları iyimserdir.

## Raporlar

`reports/` altında: `veri.md`, `tokenizer.md`, `embedding.md`, `soru_vektoru.md`, `tfidf.md`, `mlp_secimi.md`, `degerlendirme.md`, `ablation.md`, `hiz.md`; haftalık ilerleme `reports/ilerleme/`. Seçim kuralı ve sonradan yapılan değişiklikler `docs/secim_kurali.md`; iş listesi `docs/is_listesi.md`.

## Veri

TurkQP (çift etiketleri), TQP / TaPaCo ve Leipzig (yalnızca ham metin, embedding ve tokenizer korpusu), KeNet (yalnızca yerel). Sürümler ve SHA-256 değerleri `src/essoru/data.py` ve `reports/veri.md` içinde. `data/` ve `artifacts/` depoya girmez.

Tanı setleri (`diagnostics/`) Claude tarafından elle yazıldı; eğitimde kullanılmaz, rolleri `docs/secim_kurali.md` içinde sabit.
