# Ablation (val)

Seçilen aday: MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz. Her satırda bir bileşen çıkarılıp model aynı ayarla yeniden eğitildi; eşik her satırda val'de yeniden seçildi.

| Değişiklik | Val doğruluk | Val AUC | Zor farklı ret | İlgisiz ret | Ek farkı en düşük | Değişmezlik | Tutarlılık aşımı | Ham tutarlılık aşımı |
|---|---|---|---|---|---|---|---|---|
| seçilen (tam) | 0,886 | 0,936 | 0,000 | 0,977 | 0,900 | 1,000 | 0,000 | 0,203 |
| − benzerlik | 0,802 | 0,878 | 0,143 | 0,953 | 1,000 | 1,000 | 0,000 | 0,091 |
| − soru türü | 0,898 | 0,949 | 0,000 | 0,963 | 0,500 | 1,000 | 0,000 | 0,294 |
| − fark özellikleri | 0,875 | 0,930 | 0,000 | 0,983 | 0,300 | 1,000 | 0,000 | 0,077 |
| − embedding benzerliği | 0,889 | 0,937 | 0,000 | 0,987 | 1,000 | 1,000 | 0,000 | 0,196 |
| − TF-IDF | 0,860 | 0,913 | 0,000 | 0,943 | 1,000 | 1,000 | 0,000 | 0,091 |
| − artırma: oz | 0,671 | 0,636 | 0,286 | 0,910 | 0,000 | 1,000 | 0,000 | 1,000 |
| − artırma: tur | 0,886 | 0,938 | 0,000 | 0,990 | 1,000 | 1,000 | 0,000 | 0,133 |
| − artırma: ilgisiz | 0,892 | 0,937 | 0,000 | 0,967 | 1,000 | 1,000 | 0,000 | 0,140 |
| − artırma: olumsuz | 0,854 | 0,926 | 0,000 | 0,983 | 0,000 | 1,000 | 0,000 | 0,175 |
