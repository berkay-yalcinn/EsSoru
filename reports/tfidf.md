# TF-IDF kıyas tabanları

Alt doğrusal tf (1 + log tf), düzleştirilmiş idf (log((1+N)/(1+df)) + 1), L2 norm. Belgeler: train'deki benzersiz sorular. Görülmemiş parça en yüksek idf'i alır.

| Yöntem | Val ROC-AUC [%95] | Kontrollü AUC |
|---|---|---|
| TF-IDF kelime | 0,894 [0,856–0,928] | 0,689 |
| TF-IDF BPE | 0,944 [0,917–0,969] | 0,842 |
| kelime Jaccard | 0,887 [0,849–0,920] | 0,628 |

### TF-IDF kelime: örtüşme dilimlerinde AUC

| Jaccard dilimi | Çift | Pozitif | AUC |
|---|---|---|---|
| < 0,10 | 187 | 21 | 0,701 |
| 0,10–0,20 | 54 | 36 | 0,620 |
| 0,20–0,35 | 62 | 50 | 0,715 |
| ≥ 0,35 | 40 | 36 | 0,688 |

### TF-IDF BPE: örtüşme dilimlerinde AUC

| Jaccard dilimi | Çift | Pozitif | AUC |
|---|---|---|---|
| < 0,10 | 187 | 21 | 0,867 |
| 0,10–0,20 | 54 | 36 | 0,904 |
| 0,20–0,35 | 62 | 50 | 0,758 |
| ≥ 0,35 | 40 | 36 | 0,771 |

## En düşük idf'li kelimeler (soru kalıbı ve dolgu)

ne (2,72), nasıl (2,75), miyim (3,23), ve (3,50), var (3,53), mı (3,54), için (3,55), nereden (3,59), öğrenci (3,61), ders (3,76), hangi (3,78), bilgi (3,81)

Kelime sözlüğü 1.433, BPE parça sözlüğü 1.335 (BPE sözlük boyutu 4.000).
