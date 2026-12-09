# Tohum varyansı (val)

Son yapılandırma (MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz + kök bulucu, sayı ve ikame) beş tohumla yeniden eğitildi. Tohum; erken durma gruplarının ayrımını, artırma örneklemlerini ve model başlatmasını değiştirir. Tokenizer, embedding ve val kümesi sabittir; embedding tohum varyansı süre bütçesi nedeniyle ölçülmedi (Leipzig kollu tek eğitim ~7 dakika).

## Son yapılandırma

| Tohum | Val doğruluk | Val AUC | Kontrollü AUC | Zor farklı ret | İlgisiz ret | Ek farkı en düşük | Ham tutarlılık aşımı | Sınır |
|---|---|---|---|---|---|---|---|---|
| 42 | 0,898 | 0,948 | 0,847 | 0,000 | 0,977 | 0,900 | 0,140 | 5/5 |
| 1 | 0,889 | 0,944 | 0,853 | 0,000 | 0,947 | 1,000 | 0,161 | 5/5 |
| 2 | 0,904 | 0,947 | 0,845 | 0,000 | 0,967 | 1,000 | 0,168 | 5/5 |
| 3 | 0,901 | 0,945 | 0,833 | 0,000 | 0,980 | 1,000 | 0,154 | 5/5 |
| 4 | 0,889 | 0,927 | 0,771 | 0,000 | 0,963 | 0,600 | 0,168 | 4/5 |
| **ortalama** | 0,896 | 0,942 | 0,830 | 0,000 | 0,967 | 0,900 | 0,158 |  |
| **std** | 0,006 | 0,008 | 0,030 | 0,000 | 0,012 | 0,155 | 0,010 |  |

- Bütün sınırları geçen tohum: 4/5.
- Val AUC'nin tohumlar arası standart sapması 0,008. Ek geliştirmeleri alma kuralındaki 0,005'lik AUC eşiği bu değerin altında; tek tohumla verilen alma kararları bu oynamadan ayırt edilemez.

## Ön seçim ızgarasının kazananı

Aynı tohumla 72 adaylık ızgara yeniden kuruldu ve önceden yazılmış kural uygulandı.

| Tohum | Seçilen aday | Bütün sınırları geçti | Sınırları geçen aday sayısı |
|---|---|---|---|
| 42 | MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz | evet | 2 |
| 1 | MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz | evet | 4 |
| 2 | MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz | evet | 6 |
| 3 | MLP h16 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz | evet | 5 |
| 4 | LR | temel | artırma: oz+tur+ilgisiz+olumsuz | evet | 5 |

Beş tohumda 3 farklı aday seçildi.
