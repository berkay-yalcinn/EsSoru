# Ek geliştirmeler (val)

Ekler öncelik sırasıyla seçilen yapılandırmaya (MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz) eklendi; model ve artırma aynı, eşik val'de yeniden seçildi. Alınan her ek sonraki satırların tabanıdır. Alınma kuralı `docs/secim_kurali.md` değişiklik 5'te, ölçümden önce yazıldı: bütün sınırlar ve zor 'farklı' reddinde üstünlük; eşitse val AUC'sinde 0,005'ten büyük artış.

**Alınan ekler:** kök bulucu.

| Satır | Val doğruluk | Val AUC | Kontrollü AUC | Zor farklı ret | İlgisiz ret | Ek farkı en düşük | Sınır | Karar |
|---|---|---|---|---|---|---|---|---|
| seçilen (ek yok) | 0,886 | 0,936 | 0,817 | 0,000 | 0,977 | 0,900 | 5/5 | – |
| + kök bulucu | 0,904 | 0,942 | 0,826 | 0,000 | 0,973 | 1,000 | 5/5 | alındı |

Val AUC farkları bootstrap aralıklarının (±0,03 civarı) içinde; alınma kararı önceden yazılmış kurala göredir, farkın anlamlı olduğu anlamına gelmez.

## Tanı setleri (tür başına doğruluk; yalnızca rapor)

| Set/tür | seçilen (ek yok) | + kök bulucu |
|---|---|---|
| ek_farki/cogul_iyelik | 1,000 | 1,000 |
| ek_farki/durum | 0,900 | 1,000 |
| ek_farki/kisi | 1,000 | 1,000 |
| ek_farki/olumsuzluk | 1,000 | 1,000 |
| meydan_okuma/az_ortusen_es | 0,250 | 0,250 |
| meydan_okuma/cok_ortusen_farkli | 0,625 | 0,500 |
| meydan_okuma/kisaltma | 0,000 | 0,000 |
| meydan_okuma/olumsuzluk | 0,750 | 0,750 |
| tek_fark/es_anlamli_kelime | 0,833 | 1,000 |
| tek_fark/fiil_degisimi | 0,125 | 0,000 |
| tek_fark/sayi | 0,750 | 0,250 |
| tek_fark/soru_kelimesi | 1,000 | 0,833 |
| tek_fark/varlik_degisimi | 0,167 | 0,167 |
| zorlama/ayni_tur_ilgisiz | 0,900 | 0,900 |
| zorlama/es_anlamli | 0,500 | 0,375 |
| zorlama/kisaltma | 0,125 | 0,000 |
| zorlama/varlik_degisimi | 0,000 | 0,000 |

## Eklere özgü ölçümler

### Kök bulucu: morfem setinde ilk morfem doğruluğu

| Yöntem | Hepsi | fiil_cekim | isim_cekim | ses_degisimi | yapim |
|---|---|---|---|---|---|
| kök bulucu (embedding sözlüğüyle) | 0,605 | 0,462 | 0,780 | 0,000 | 0,000 |
| kök bulucu (sözlüksüz) | 0,449 | 0,385 | 0,560 | 0,000 | 0,000 |
| BPE ilk parça | 0,299 | 0,256 | 0,308 | 0,000 | 0,545 |

Set ses değişimini yüzey biçimiyle yazar (rengi → reng); kök bulucu sözlük biçimini verir (renk), bu yüzden o türde 0 alır. Yapım ekleri bilerek soyulmaz. Ek listesi ve aday seçme kuralı bu setteki hatalara bakılarak düzeltildi; bu nedenle buradaki doğruluk iyimserdir.
