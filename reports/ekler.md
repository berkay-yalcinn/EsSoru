# Ek geliştirmeler (val)

Ekler öncelik sırasıyla seçilen yapılandırmaya (MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz) eklendi; model ve artırma aynı, eşik val'de yeniden seçildi. Alınan her ek sonraki satırların tabanıdır. Alınma kuralı `docs/secim_kurali.md` değişiklik 5'te, ölçümden önce yazıldı: bütün sınırlar ve zor 'farklı' reddinde üstünlük; eşitse val AUC'sinde 0,005'ten büyük artış.

**Alınan ekler:** kök bulucu, sayı ve ikame.

| Satır | Val doğruluk | Val AUC | Kontrollü AUC | Zor farklı ret | İlgisiz ret | Ek farkı en düşük | Sınır | Karar |
|---|---|---|---|---|---|---|---|---|
| seçilen (ek yok) | 0,886 | 0,936 | 0,817 | 0,000 | 0,977 | 0,900 | 5/5 | – |
| + kök bulucu | 0,904 | 0,942 | 0,826 | 0,000 | 0,973 | 1,000 | 5/5 | alındı |
| + KeNet | 0,907 | 0,945 | 0,833 | 0,000 | 0,973 | 1,000 | 5/5 | alınmadı (ölçüt) |
| + kapsam | 0,889 | 0,931 | 0,806 | 0,000 | 0,973 | 0,900 | 5/5 | alınmadı (ölçüt) |
| + sayı ve ikame | 0,898 | 0,948 | 0,847 | 0,000 | 0,977 | 0,900 | 5/5 | alındı |
| + TQP kalıp eşdeğerliği | 0,907 | 0,946 | 0,837 | 0,000 | 0,970 | 1,000 | 5/5 | alınmadı (ölçüt) |
| + kısaltma artırması (500 çift) | 0,904 | 0,943 | 0,830 | 0,000 | 0,967 | 1,000 | 5/5 | alınmadı (ölçüt) |
| + sayı değiştirme artırması (5 çift) | 0,904 | 0,945 | 0,836 | 0,000 | 0,967 | 1,000 | 5/5 | alınmadı (ölçüt) |
| + kelime ikamesi artırması (500 çift) | 0,895 | 0,942 | 0,851 | 0,000 | 0,980 | 1,000 | 5/5 | alınmadı (ölçüt) |

Val AUC farkları bootstrap aralıklarının (±0,03 civarı) içinde; alınma kararı önceden yazılmış kurala göredir, farkın anlamlı olduğu anlamına gelmez.

## Tanı setleri (tür başına doğruluk; yalnızca rapor)

| Set/tür | seçilen (ek yok) | + kök bulucu | + KeNet | + kapsam | + sayı ve ikame | + TQP kalıp eşdeğerliği | + kısaltma artırması (500 çift) | + sayı değiştirme artırması (5 çift) | + kelime ikamesi artırması (500 çift) |
|---|---|---|---|---|---|---|---|---|---|
| ek_farki/cogul_iyelik | 1,000 | 1,000 | 1,000 | 0,900 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| ek_farki/durum | 0,900 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| ek_farki/kisi | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| ek_farki/olumsuzluk | 1,000 | 1,000 | 1,000 | 1,000 | 0,900 | 1,000 | 1,000 | 1,000 | 1,000 |
| meydan_okuma/az_ortusen_es | 0,250 | 0,250 | 0,250 | 0,250 | 0,250 | 0,250 | 0,250 | 0,250 | 0,250 |
| meydan_okuma/cok_ortusen_farkli | 0,625 | 0,500 | 0,500 | 0,500 | 0,500 | 0,500 | 0,500 | 0,500 | 0,500 |
| meydan_okuma/kisaltma | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 1,000 | 0,000 | 0,000 |
| meydan_okuma/olumsuzluk | 0,750 | 0,750 | 0,500 | 0,750 | 0,500 | 0,500 | 0,500 | 0,500 | 0,750 |
| tek_fark/es_anlamli_kelime | 0,833 | 1,000 | 0,833 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 0,333 |
| tek_fark/fiil_degisimi | 0,125 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |
| tek_fark/sayi | 0,750 | 0,250 | 0,250 | 0,500 | 0,000 | 0,500 | 0,750 | 0,750 | 1,000 |
| tek_fark/soru_kelimesi | 1,000 | 0,833 | 0,833 | 1,000 | 0,833 | 0,833 | 0,833 | 0,833 | 0,833 |
| tek_fark/varlik_degisimi | 0,167 | 0,167 | 0,167 | 0,167 | 0,000 | 0,000 | 0,000 | 0,000 | 0,333 |
| zorlama/ayni_tur_ilgisiz | 0,900 | 0,900 | 0,900 | 0,800 | 0,900 | 0,800 | 0,900 | 0,900 | 0,900 |
| zorlama/es_anlamli | 0,500 | 0,375 | 0,375 | 0,250 | 0,500 | 0,625 | 0,250 | 0,500 | 0,625 |
| zorlama/kisaltma | 0,125 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 1,000 | 0,000 | 0,000 |
| zorlama/varlik_degisimi | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,250 |

## Eklere özgü ölçümler

### Kök bulucu: morfem setinde ilk morfem doğruluğu

| Yöntem | Hepsi | fiil_cekim | isim_cekim | ses_degisimi | yapim |
|---|---|---|---|---|---|
| kök bulucu (embedding sözlüğüyle) | 0,605 | 0,462 | 0,780 | 0,000 | 0,000 |
| kök bulucu (sözlüksüz) | 0,449 | 0,385 | 0,560 | 0,000 | 0,000 |
| BPE ilk parça | 0,299 | 0,256 | 0,308 | 0,000 | 0,545 |

Set ses değişimini yüzey biçimiyle yazar (rengi → reng); kök bulucu sözlük biçimini verir (renk), bu yüzden o türde 0 alır. Yapım ekleri bilerek soyulmaz. Ek listesi ve aday seçme kuralı bu setteki hatalara bakılarak düzeltildi; bu nedenle buradaki doğruluk iyimserdir.

### KeNet: özelliklerin devreye girme sıklığı

| Bölüm | Etiket | Çift | Zıt anlam bulunan | Ortalama eş anlam kapsama | Kapsama = 1 |
|---|---|---|---|---|---|
| train | farklı | 1.682 | 12 | 0,010 | 6 |
| train | aynı | 1.069 | 20 | 0,074 | 65 |
| val | farklı | 200 | 0 | 0,005 | 0 |
| val | aynı | 143 | 2 | 0,064 | 6 |

Zıt anlam ilişkisi her iki etikette de az ve seyrek bulunuyor; tabloda 'aynı' çiftlerde daha sık. KeNet ilişkileri kelime düzeyinde olduğu için soru anlamını tek başına belirlemiyor.
