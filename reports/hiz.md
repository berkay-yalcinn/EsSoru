# Hız

Tek makinede, NumPy tek iş parçacığıyla ölçüldü (paralel adımlar süreç havuzu kullanır).

## Çıkarım

| Ölçüm | Değer |
|---|---|
| model ve kaynakların yüklenmesi | 0,32 sn |
| val çiftleri, soğuk önbellek (343 çift) | 0,08 sn (4.355 çift/sn) |
| val çiftleri, sıcak önbellek | 0,5 ms |
| yeni tek çift (iki yeni soru) | 0,8 ms |
| BPE kodlama (846 kelime, önbelleksiz) | 231.882 kelime/sn |
| kelime vektörü (846 kelime) | 46.805 kelime/sn |
| en yakın 10 komşu (tek kelime) | 28,7 ms |

## Zincir adım süreleri (`run_all.py`)

Temiz: `artifacts/` boşken (ham veri indirilmiş). Önbellekli: son çalıştırma. Hiç indirilmemiş makinede indirme süresi bağlantıya göre eklenir.

| Adım | Temiz (sn) | Önbellekli (sn) |
|---|---|---|
| indir | 1,3 | 0,9 |
| hazirla | 11,8 | 11,7 |
| tokenizer | 39,3 | 0,6 |
| embedding | 421,6 | 4,1 |
| soru_vektoru | 2,8 | 2,8 |
| siniflandirici | 38,1 | 39,1 |
| hiz | 1,0 | 1,1 |
| test | 0,0 | 0,0 |
| toplam | 515,9 | 60,2 |

Önbellek: tokenizer ve embedding yapılandırmaları `artifacts/bpe`, `artifacts/emb` altında yapılandırma özetine göre saklanır; ikinci çalıştırmada yeniden eğitilmez.
