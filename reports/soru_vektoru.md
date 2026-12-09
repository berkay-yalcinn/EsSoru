# Soru vektörü

Soru vektörü seçilen embedding'in kelime vektörlerinden kurulur. Ortak yön (ilk temel bileşen) yalnızca train sorularından hesaplanır. Seçim kuralı: val ROC-AUC'si en yüksek seçenek.

| Seçenek | Açıklama | Val ROC-AUC [%95] | Kontrollü AUC |
|---|---|---|---|
| tfidf_pc **(seçildi)** | idf ağırlıklı, ortak yön çıkarılmış | 0,914 [0,883–0,941] | 0,820 |
| sif_pc | SIF ağırlıklı, ortak yön çıkarılmış | 0,910 [0,879–0,938] | 0,827 |
| tfidf | idf ağırlıklı ortalama | 0,894 [0,860–0,924] | 0,773 |
| ortalama_pc | ortalama, ortak yön çıkarılmış | 0,890 [0,853–0,920] | 0,712 |
| sif | SIF ağırlıklı ortalama, a/(a+p(w)), a=1e-3 | 0,884 [0,847–0,917] | 0,780 |
| ortalama | kelime vektörlerinin düz ortalaması | 0,876 [0,840–0,910] | 0,671 |
| kıyas: TF-IDF kelime |  | 0,894 [0,856–0,928] | 0,689 |
| kıyas: TF-IDF BPE |  | 0,944 [0,917–0,969] | 0,842 |
| kıyas: kelime Jaccard |  | 0,887 [0,849–0,920] | 0,628 |

![soru vektörü](grafikler/soru_vektoru.svg)

Seçenekler arasındaki en büyük fark 0,038; seçilenin bootstrap yarı genişliği 0,029.

## Örtüşme dilimlerinde AUC (seçilen seçenek)

| Jaccard dilimi | Çift | Pozitif | AUC |
|---|---|---|---|
| < 0,10 | 187 | 21 | 0,911 |
| 0,10–0,20 | 54 | 36 | 0,753 |
| 0,20–0,35 | 62 | 50 | 0,678 |
| ≥ 0,35 | 40 | 36 | 0,708 |
