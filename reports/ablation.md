# Ablation (val)

Seçilen aday: MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz + kök bulucu, sayı ve ikame. Her satırda bir bileşen çıkarılıp model aynı ayarla yeniden eğitildi; eşik her satırda val'de yeniden seçildi.

| Değişiklik | Val doğruluk | Val AUC | Zor farklı ret | İlgisiz ret | Ek farkı en düşük | Değişmezlik | Tutarlılık aşımı | Ham tutarlılık aşımı |
|---|---|---|---|---|---|---|---|---|
| seçilen (tam) | 0,898 | 0,948 | 0,000 | 0,977 | 0,900 | 1,000 | 0,000 | 0,140 |
| − benzerlik | 0,851 | 0,903 | 0,143 | 0,987 | 0,900 | 1,000 | 0,000 | 0,126 |
| − soru türü | 0,907 | 0,947 | 0,000 | 0,983 | 0,500 | 1,000 | 0,000 | 0,315 |
| − fark özellikleri | 0,892 | 0,941 | 0,143 | 0,993 | 0,200 | 1,000 | 0,000 | 0,126 |
| − embedding benzerliği | 0,892 | 0,938 | 0,000 | 0,990 | 0,700 | 1,000 | 0,000 | 0,147 |
| − TF-IDF | 0,875 | 0,920 | 0,000 | 0,970 | 1,000 | 1,000 | 0,000 | 0,091 |
| − ek: kök bulucu | 0,869 | 0,931 | 0,000 | 0,980 | 1,000 | 1,000 | 0,000 | 0,175 |
| − ek: sayı ve ikame | 0,904 | 0,942 | 0,000 | 0,973 | 1,000 | 1,000 | 0,000 | 0,140 |
| − artırma: oz | 0,668 | 0,675 | 0,286 | 0,937 | 0,000 | 1,000 | 0,000 | 1,000 |
| − artırma: tur | 0,901 | 0,942 | 0,000 | 0,980 | 1,000 | 1,000 | 0,000 | 0,238 |
| − artırma: ilgisiz | 0,907 | 0,946 | 0,143 | 0,977 | 1,000 | 1,000 | 0,000 | 0,182 |
| − artırma: olumsuz | 0,883 | 0,940 | 0,143 | 0,987 | 0,000 | 1,000 | 0,000 | 0,224 |
