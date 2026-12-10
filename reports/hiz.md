# Hız

Tek makinede, NumPy tek iş parçacığıyla ölçüldü (paralel adımlar süreç havuzu kullanır).

## Çıkarım

| Ölçüm | Değer |
|---|---|
| model ve kaynakların yüklenmesi | 0,26 sn |
| val çiftleri, soğuk önbellek (343 çift) | 0,15 sn (2.329 çift/sn) |
| val çiftleri, sıcak önbellek | 0,6 ms |
| yeni tek çift (iki yeni soru) | 1,4 ms |
| BPE kodlama (846 kelime, önbelleksiz) | 228.790 kelime/sn |
| kelime vektörü (846 kelime) | 45.277 kelime/sn |
| en yakın 10 komşu (tek kelime) | 28,6 ms |

## Zincir adım süreleri (`run_all.py`)

Temiz: `artifacts/` boşken (ham veri indirilmiş). Önbellekli: son çalıştırma. Hiç indirilmemiş makinede indirme süresi bağlantıya göre eklenir.

| Adım | Temiz (sn) | Önbellekli (sn) |
|---|---|---|
| indir | 0,8 | 0,8 |
| hazirla | 12,8 | 12,8 |
| tokenizer | 37,2 | 0,5 |
| embedding | 418,7 | 4,0 |
| soru_vektoru | 2,8 | 2,8 |
| siniflandirici | 51,7 | 53,0 |
| aktif | 24,9 | 25,3 |
| hiz | 1,2 | 1,2 |
| test | 0,0 | 0,0 |
| toplam | 550,0 | 100,3 |

Önbellek: tokenizer ve embedding yapılandırmaları `artifacts/bpe`, `artifacts/emb` altında yapılandırma özetine göre saklanır; ikinci çalıştırmada yeniden eğitilmez.
