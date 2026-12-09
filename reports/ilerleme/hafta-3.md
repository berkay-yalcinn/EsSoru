# Hafta 3: sınıflandırıcı, değerlendirme, zincir (2026-12-10)

## Yapılanlar
- 17 çift özelliği, soru türü, veri artırma (kendisi, tür değiştirme, ilgisiz, olumsuzlama), LR/MLP/Platt, VE birleşimi (#6).
- 72 adaylık ızgara, kabul sınırları, değerlendirme ve ablation raporları; `run_all.py`, hız raporu, tek seferlik test betiği, Gradio demosu (#7).

## Ölçülen sonuçlar (val)
- Seçilen: MLP (64 gizli, l2 0,01), temel özellikler, dört artırma. Doğruluk 0,886, AUC 0,936, ilgisiz ret 0,977, ek farkı en düşük 0,900, değişmezlik 1,000, ECE 0,056.
- TF-IDF BPE tek başına AUC 0,944; aralıklar örtüşüyor. Yüksek örtüşme diliminde (Jaccard ≥ 0,35) seçilen 0,333, TF-IDF BPE 0,771.
- Zor 'farklı' ret 0,000 (n=7).

## Sorunlar ve kararlar
- İlk ızgarada bütün adaylar ek farkı setinin olumsuzluk türünde 0 aldı; kural tabanlı olumsuzlama artırması eklendi (değişiklik kaydı 3).
- Tutarlılık sınırı: kendisiyle eşleşen soru, emin olunan gerçek çiftlerden düşük puan alıyordu. Puan tavanı eklendi, tavansız değer ayrıca raporlanıyor (değişiklik kaydı 4).
- Özellik matrisi set sırası yüzünden süreçten sürece son basamakta değişiyordu; düzeltildi, raporlar artık birebir tekrarlanıyor.

## Sonraki adım
Ek geliştirmeler (#8–#17), test kümesinde tek seferlik değerlendirme (#18), Colab (#19).
