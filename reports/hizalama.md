# Deney: kelime hizalamalı model (val)

Decomposable attention (Parikh vd., 2016) NumPy ile yazıldı; gradyanlar elle türetildi ve her parametre sayısal gradyanla denetlendi (`tests/test_alignment.py`). Kelime vektörleri seçilen embedding'den, sabit. Hizalama ve karşılaştırma tek katmanlı tanh; çıkış [va+vb, va⊙vb, |va−vb|] üzerinde doğrusal, bu yüzden model simetrik. Eğitim: train fit çiftleri + artırma (oz+tur+ilgisiz+olumsuz), 4.082 çift; erken durma ve Platt yalnızca gerçek ES çiftlerinde.

Eğitim 13 dönem sürdü (13,3 sn). Bu bir deneydir; ana sisteme alınmadı (değişiklik 5 yalnızca özellik/artırma eklerini kapsar, ayrı model için önceden yazılmış kural yok).

| Yöntem | Doğruluk | AUC [%95] | Kontrollü AUC | Zor farklı ret | İlgisiz ret | Ek farkı en düşük | Değişmezlik | Ham tutarlılık aşımı |
|---|---|---|---|---|---|---|---|---|
| hizalamalı model (h=64) | 0,706 | 0,726 [0,670–0,779] | 0,600 | 0,286 | 0,847 | 0,500 | 1,000 | 0,000 |
| MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz + kök bulucu, sayı ve ikame | 0,898 | 0,948 [0,923–0,969] | 0,847 | 0,000 | 0,977 | 0,900 | 1,000 | 0,140 |
| ortalama (hizalama + son model) | 0,872 | 0,923 [0,892–0,950] | 0,785 | 0,000 | 0,957 | 0,800 | 1,000 | 0,000 |

## Örtüşme dilimlerinde AUC

| Yöntem | < 0,10 | 0,10–0,20 | 0,20–0,35 | ≥ 0,35 |
|---|---|---|---|---|
| hizalamalı model (h=64) | 0,729 (n=187) | 0,631 (n=54) | 0,472 (n=62) | 0,153 (n=40) |
| MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz + kök bulucu, sayı ve ikame | 0,930 (n=187) | 0,884 (n=54) | 0,800 (n=62) | 0,483 (n=40) |
| ortalama (hizalama + son model) | 0,877 (n=187) | 0,873 (n=54) | 0,722 (n=62) | 0,333 (n=40) |

## Erken durma kaybı

Dönem başına ES kaybı: 0,630, 0,564, 0,498, 0,476, 0,478, 0,482, 0,476, 0,475, 0,525, 0,529, 0,527, 0,535, 0,563.
