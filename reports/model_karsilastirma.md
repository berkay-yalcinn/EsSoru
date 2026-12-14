# EsSoru ile essoru-demo modelinin karşılaştırması

İki model de TurkQP üzerinde eğitildi ve ham dosya aynı (SHA-256 `bbf58dca…`). Ama iki proje veriyi farklı temizleyip farklı ayırdı. Bu yüzden bir modelin test kümesi, öteki modelin eğitim verisinde yer alıyor.

## Yöntem

- **essoru-demo:** `essoru-demo` deposundaki `model/demo_engine.pkl.gz`. Karar: ham puan ≥ 0,691.
- **EsSoru:** Seçilen model (`artifacts/model.pkl`). Karar: puan > 0,240.
- **Önceki projenin ayrımı:** `essoru-prototip` deposunun kendi koduyla yeniden üretildi (seed 42; train 2749, val 344, test 344). Sayılar o projenin `reports/data_stats.md` dosyasıyla aynı.
- **"Gördü":** Bir çiftin sorularından biri, temizlenmiş haliyle, o modelin train ya da val kümesinde geçiyorsa model o çifti görmüş sayılır.

Hiçbir modelde değişiklik yapılmadı; yalnızca puanlama yapıldı.

## Sızıntı

| Test kümesi | Çift | Aynı çift essoru-demo eğitiminde | Aynı çift EsSoru eğitiminde |
|---|---|---|---|
| EsSoru testi | 343 | 318 | 0 |
| essoru-demo testi | 344 | 0 | 319 |
| İkisinin de görmediği | 25 | 0 | 0 |

Her modelin test kümesindeki çiftlerin %93'ü, etiketleriyle birlikte, öteki modelin eğitim verisinde var. Bu yüzden ilk iki satır adil bir karşılaştırma değil: her satırda modellerden biri kopya çekmiş durumda.

## Sonuçlar

| Küme | Çift (pozitif) | EsSoru doğruluk / AUC / F1 | essoru-demo doğruluk / AUC / F1 |
|---|---|---|---|
| İkisinin de görmediği | 25 (18) | 0,840 / 0,810 / 0,895 | 0,720 / 0,786 / 0,788 |
| EsSoru testi (essoru-demo gördü) | 343 (143) | 0,787 / 0,883 / 0,786 | 0,802 / 0,900 / 0,734 |
| essoru-demo testi (EsSoru gördü) | 344 (192) | 0,797 / 0,890 / 0,838 | 0,767 / 0,843 / 0,787 |

## Yorum

- **Adil olan tek küme** ikisinin de görmediği 25 çift. Orada EsSoru 21, essoru-demo 18 çifti doğru biliyor. İki modelin ayrıştığı 7 çiftin 5'inde EsSoru, 2'sinde essoru-demo haklı. Bu fark istatistiksel olarak anlamlı değil (McNemar kesin testi, p = 0,453). Küme küçük ve 18 farklı sorudan, birkaç konudan (danışman, ders seçimi, bilişim) oluşuyor.
- **Sızıntılı kümelerde** her model, eğitimde gördüğü kümede daha iyi. Bu beklenen bir sonuç ve modellerin gücü hakkında bilgi vermiyor.
- **Sonuç:** Eldeki veriyle iki modelden birinin açıkça daha iyi olduğu söylenemez. Güvenilir bir karşılaştırma için iki modeli aynı ayrımla yeniden eğitmek ya da ikisinin de görmediği yeni, etiketli bir test kümesi toplamak gerekir.
