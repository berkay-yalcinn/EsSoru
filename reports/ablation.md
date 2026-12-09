# Ablation (val)

Seçilen aday: MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz + kök bulucu. Her satırda bir bileşen çıkarılıp model aynı ayarla yeniden eğitildi; eşik her satırda val'de yeniden seçildi.

| Değişiklik | Val doğruluk | Val AUC | Zor farklı ret | İlgisiz ret | Ek farkı en düşük | Değişmezlik | Tutarlılık aşımı | Ham tutarlılık aşımı |
|---|---|---|---|---|---|---|---|---|
| seçilen (tam) | 0,904 | 0,942 | 0,000 | 0,973 | 1,000 | 1,000 | 0,000 | 0,140 |
| − benzerlik | 0,854 | 0,900 | 0,143 | 0,983 | 0,900 | 1,000 | 0,000 | 0,105 |
| − soru türü | 0,901 | 0,945 | 0,000 | 0,980 | 0,500 | 1,000 | 0,000 | 0,336 |
| − fark özellikleri | 0,895 | 0,940 | 0,143 | 0,983 | 0,300 | 1,000 | 0,000 | 0,070 |
| − embedding benzerliği | 0,895 | 0,938 | 0,000 | 0,983 | 0,900 | 1,000 | 0,000 | 0,147 |
| − TF-IDF | 0,878 | 0,923 | 0,143 | 0,983 | 0,900 | 1,000 | 0,000 | 0,084 |
| − ek: kök bulucu | 0,886 | 0,937 | 0,000 | 0,977 | 0,900 | 1,000 | 0,000 | 0,203 |
| − artırma: oz | 0,659 | 0,622 | 0,286 | 0,903 | 0,000 | 1,000 | 0,000 | 1,000 |
| − artırma: tur | 0,895 | 0,943 | 0,000 | 0,987 | 1,000 | 1,000 | 0,000 | 0,119 |
| − artırma: ilgisiz | 0,901 | 0,940 | 0,000 | 0,977 | 0,900 | 1,000 | 0,000 | 0,133 |
| − artırma: olumsuz | 0,883 | 0,935 | 0,143 | 0,990 | 0,000 | 1,000 | 0,000 | 0,175 |
