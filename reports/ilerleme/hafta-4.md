# Hafta 4: ek geliştirmeler, deneyler, demo ve Colab (2026-12-10)

## Yapılanlar
- Ekler, ölçümden önce yazılmış kurala göre (değişiklik kaydı 5) sırayla denendi (#8–#11, #13):
  - **Alındı:** kural tabanlı kök bulucu, sayı ve ikame özellikleri.
  - **Alınmadı:** KeNet zıt/eş anlam, kapsam, TQP kalıp eşdeğerliği, kısaltma / sayı değiştirme / kelime ikamesi artırmaları.
- Tohum varyansı (#14), hata analizi (#15), aktif öğrenme aday listesi (#17), kelime hizalamalı model deneyi (#12), demo iyileştirmeleri (#16), Colab defteri (#19).

## Ölçülen sonuçlar (val)
- Son sistem: doğruluk 0,898 [0,861–0,926], AUC 0,948 [0,923–0,969], kontrollü AUC 0,847, eşik 0,240. Bütün kabul sınırlarını geçiyor.
- Ekler öncesi seçilen: 0,886 / 0,936. TF-IDF BPE tek başına: 0,904 / 0,944. Aralıklar örtüşüyor.
- Beş tohumda son yapılandırma: doğruluk 0,896 ± 0,006, AUC 0,942 ± 0,008; tohumların 4/5'i bütün sınırları geçiyor.
- Hizalamalı model tek başına AUC 0,726; ana sisteme alınmadı.
- Hata analizi: 29 yanlış 'aynı', 6 yanlış 'farklı'. Olumsuzluğu uyuşmayan çiftlerde hata oranı 5/9; hepsi "değil"in yüklemi olumsuzlamadığı tek bir sorudan geliyor. Hatalar 8 val grubundan ikisinde yoğun (11 ve 10).

## Sorunlar ve kararlar
- Tohumlar arası AUC sapması (0,008), ek alma eşiğinden (0,005) büyük. Bu yüzden tek tohumla verilen alma kararları gürültüden ayırt edilemez. Kural değiştirilmedi, not olarak belgelendi.
- Kısaltma artırması tanı setindeki kısaltma türlerini 0'dan 1,0'a çıkarıyor. Val'de bu tür örnek olmadığı için kural onu almadı.
- Demodaki benzer soru arama, modelin yanlış 'aynı'ya yatkınlığını gösteriyor: "ne yapmam gerekiyor" kalıbını paylaşan ilgisiz sorular eşiği geçiyor.
- Tanı setleri Claude tarafından yazıldı. Kök bulucunun kuralları morfem setine bakılarak düzeltildi; o setteki ölçüm iyimserdir.

## Zincir ve test
- Temiz zincir 550,0 sn, önbellekli 100,3 sn. Bir önceki temiz çalıştırma makine yükü yüzünden 851 sn sürmüştü. İki çalıştırmada seçimler birebir aynıydı.
- Test kümesi bir kez kullanıldı (#18). Son sistem 0,787 doğruluk ve 0,883 AUC aldı. Val'den belirgin düşüş var; testte en yüksek AUC embedding kosinüste (0,903). Ayrıntı `reports/test_sonuc.md` içinde. Test sonrasında değişiklik yapılmadı.

## Sonraki adım
- Ekip, aktif öğrenme listesini etiketleyebilir.
- Val/test için daha çok grup gerekiyor: yeni bir ayrımla taze bir test kümesi kurulabilir.
