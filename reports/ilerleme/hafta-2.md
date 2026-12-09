# Hafta 2: embedding ve soru vektörü (2026-12-09 – 2026-12-10)

## Yapılanlar
- Alt parçalı skip-gram + negatif örnekleme, NumPy ile elle türetilmiş gradyan ve sayısal gradyan denetimi (#4).
- TF-IDF (kelime, BPE) ve altı soru vektörü seçeneği; seçim kuralı sonuçlardan önce `docs/secim_kurali.md` içinde sabitlendi (#5).

## Ölçülen sonuçlar
- Embedding: soru + Leipzig (15 bin cümle) seçildi; val kontrollü AUC 0,671 (eğitilmemiş vektörler 0,617), düz AUC 0,876, sözlük 22.872 kelime, rastgele kelime çifti kosinüsü 0,258.
- Soru vektörü: idf ağırlıklı + ortak yön çıkarılmış; val AUC 0,914, kontrollü AUC 0,820.

## Sorunlar ve kararlar
- Hata: mini-batch'te aynı satıra gelen gradyanlar toplanıyordu, vektörler tek yöne çöktü (rastgele çift kosinüsü 0,9999). Satır başına ortalamaya geçildi (`fix:` commit'i ve test).
- Eğitilmemiş n-gram vektörleri düz val AUC'de eğitilmişleri geçti; embedding ölçütü kontrollü AUC'ye çevrildi (değişiklik kaydı 1).
- Duvar saati eşitlik bozucu güvenilmez çıktı; token × dönem kullanıldı, korpus kolları seçime alındı (değişiklik kaydı 2).

## Sonraki adım
Çift özellikleri, sınıflandırıcı ızgarası ve kabul sınırları.
