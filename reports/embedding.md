# Embedding

Alt parçalı skip-gram + negatif örnekleme (`src/essoru/embedding.py`), NumPy ile elle gradyan, float32. Kelime vektörü: kelime kimliği + harf 3–5 n-gramları (100 bin FNV-1a kovası) + isteğe bağlı BPE parçalarının ortalaması. Mini-batch (512 çift); bir satır toplu içinde k kez geçerse gradyanı k'ya bölünür.

Seçim ölçütü: val'de soru vektörü (ortalama) kosinüsünün **örtüşmeye göre kontrollü** ROC-AUC'si; 0,005 içinde kalanlarda eğitim süresi kısa olan. Ölçüt sonuçlar görüldükten sonra düz AUC'den değiştirildi; gerekçe `docs/secim_kurali.md` değişiklik kaydı 1'de.

Taban: boyut 100, pencere 4, 10 negatif, 8 dönem, lr 1,0, alt örnekleme 1e-4, harf n-gramı, soru korpusu (TurkQP train soruları + TQP).

Eşitlikte (0,005 içinde) hesap maliyeti (token × dönem) düşük olan seçilir; korpus kolları da seçime girer (değişiklik kaydı 2).

## Izgara: soru korpusunda 16 yapılandırma, iki korpus kolu ve eğitilmemiş kıyas

| Tabandan fark | Token | Eğitim (sn) | Son kayıp | Val kontrollü AUC | Val AUC [%95] |
|---|---|---|---|---|---|
| korpus=soru+leipzig **(seçildi)** | 295.989 | 445,2 | 2,027 | 0,671 | 0,876 [0,840–0,910] |
| korpus=soru+tapaco | 276.495 | 252,8 | 1,557 | 0,633 | 0,861 [0,822–0,901] |
| lr=0.25 | 89.400 | 96,1 | 3,252 | 0,628 | 0,835 [0,791–0,875] |
| subword=ngram+bpe, lr=0.25 | 89.400 | 100,7 | 3,249 | 0,621 | 0,832 [0,788–0,874] |
| eğitilmemiş (0 dönem, kıyas) | 89.400 | 0,8 | – | 0,617 | 0,878 [0,838–0,913] |
| window=2, lr=0.25 | 89.400 | 83,0 | 3,269 | 0,617 | 0,830 [0,786–0,871] |
| subsample=0.001 | 89.400 | 166,2 | 1,731 | 0,608 | 0,848 [0,808–0,889] |
| subword=ngram+bpe, window=2, lr=0.25 | 89.400 | 88,9 | 3,269 | 0,606 | 0,827 [0,784–0,868] |
| subword=ngram+bpe, subsample=0.001 | 89.400 | 170,7 | 1,761 | 0,568 | 0,837 [0,795–0,881] |
| subsample=0.001, window=2 | 89.400 | 144,6 | 1,732 | 0,562 | 0,828 [0,786–0,870] |
| subword=ngram+bpe | 89.400 | 100,9 | 2,505 | 0,556 | 0,828 [0,782–0,870] |
| taban | 89.400 | 96,4 | 2,403 | 0,551 | 0,832 [0,788–0,874] |
| subword=ngram+bpe, subsample=0.001, window=2 | 89.400 | 150,5 | 1,762 | 0,550 | 0,826 [0,783–0,869] |
| window=2 | 89.400 | 82,9 | 2,666 | 0,550 | 0,813 [0,766–0,858] |
| subword=ngram+bpe, window=2 | 89.400 | 88,3 | 2,757 | 0,535 | 0,802 [0,755–0,846] |
| subsample=0.001, lr=0.25 | 89.400 | 166,1 | 3,167 | 0,514 | 0,753 [0,700–0,803] |
| subword=ngram+bpe, subsample=0.001, lr=0.25 | 89.400 | 170,9 | 3,198 | 0,512 | 0,747 [0,692–0,799] |
| subsample=0.001, window=2, lr=0.25 | 89.400 | 145,5 | 3,235 | 0,506 | 0,731 [0,675–0,783] |
| subword=ngram+bpe, subsample=0.001, window=2, lr=0.25 | 89.400 | 149,7 | 3,251 | 0,495 | 0,725 [0,670–0,780] |

Eğitilmemiş satır: kayıp hiç düşmeden, yalnızca rastgele başlatılmış harf n-gramı vektörlerinin ortalaması. Düz val AUC'si 0,878, kontrollü AUC'si 0,617. Eğitimin katkısı bu satırla kıyaslanarak okunmalı.

- soru+tapaco (TaPaCo'dan 50 bin cümle, taban ayar): kontrollü AUC farkı 0,081, düz AUC farkı 0,029, eğitim 253 sn (soru korpusu 96 sn).
- soru+leipzig (Leipzig'den 15 bin cümle, taban ayar): kontrollü AUC farkı 0,120, düz AUC farkı 0,044, eğitim 445 sn (soru korpusu 96 sn).

![ızgara](grafikler/embedding_izgara.svg)

Kırmızı kesikli çizgi: eğitilmemiş vektörlerin kontrollü AUC'si.

Seçilen: **korpus=soru+leipzig**, kontrollü AUC 0,671, düz AUC 0,876 [0,840–0,910], sözlük 22.872 kelime.

![kayıp](grafikler/embedding_kayip.svg)

Sözlükteki rastgele 3.000 kelime çiftinin ortalama kosinüsü: 0,258 (ortak yön göstergesi; 1'e yakınsa vektörler tek yöne çökmüş demektir).

## En yakın komşular (seçilen model)

| Kelime | En yakın 6 kelime (kosinüs) | Durum |
|---|---|---|
| burs | başvurmam (0,72), bursluyum (0,70), bursu (0,68), bursum (0,67), başvurmalıyım (0,67), başvuruyu (0,65) | sözlükte |
| yurt | dışından (0,78), yurtdışında (0,72), dışında (0,72), yurtdışına (0,67), yurtdışı (0,63), dışına (0,61) | sözlükte |
| kütüphane | kütüphanenin (0,91), kütüphaneler (0,91), kütüphaneci (0,91), kütüphanesi (0,90), kütüphaneden (0,89), kütüphanesine (0,89) | sözlükte |
| sınav | sınavda (0,69), sınava (0,68), sınavlar (0,68), sınavlara (0,68), sınavında (0,64), sınavına (0,62) | sözlükte |
| ücret | ücretin (0,80), asgari (0,75), ücrete (0,74), ücretini (0,73), ücretler (0,70), ücreti (0,69) | sözlükte |
| başvuru | başvurum (0,87), başvuruları (0,85), başvuruda (0,84), başvurulan (0,84), başvurularında (0,83), başvurularının (0,83) | sözlükte |
| nerede | neredesin (0,79), neredeler (0,78), nereden (0,75), nerededir (0,72), neredeyiz (0,71), nasıl (0,68) | sözlükte |
| kaçta | kalkar (0,71), kalkarsın (0,70), yokohamaya (0,70), varırsın (0,68), varacaksın (0,67), saat (0,67) | sözlükte |
| hoca | hocanın (0,78), hocam (0,70), hocamız (0,69), hocamızın (0,65), değişikliğe (0,54), değişikliği (0,54) | sözlükte |
| erasmus | erasmusa (0,83), lisansüstü (0,66), üniversitesinin (0,66), üniversitesinde (0,66), üniversitenin (0,65), üniversiteniz (0,63) | sözlükte |
| staj | stajda (0,71), güvenebilirim (0,62), öğrenebilirim (0,62), gönüllü (0,62), güvenebiliriz (0,61), ekstra (0,61) | sözlükte |
| mezuniyet | mezunuyum (0,70), mezunum (0,70), mezunu (0,69), mezunudur (0,65), mezunlar (0,65), programımı (0,63) | sözlükte |

Sözlük dışı kelimeler (yalnızca alt parçalarla):

| Kelime | En yakın 5 kelime |
|---|---|
| burslarımızdan | kurslarımız (0,79), burslar (0,78), bursların (0,73), burslardan (0,72), okullarımızda (0,70) |
| kütüphanecilerimiz | kütüphaneci (0,87), kütüphane (0,83), kütüphaneler (0,81), kütüphanesine (0,80), kütüphaneden (0,79) |
| başvurulabilecek | başvuruları (0,85), başvurulan (0,84), başvurularında (0,83), başvurularının (0,82), başvurular (0,82) |

## Kelime benzerlik seti (Spearman)

`diagnostics/kelime_benzerlik.tsv` (60 çift, elle puanlandı, yalnızca rapor): Spearman ρ = 0,334 (60 çift kapsandı).

| Tür | Çift | Ortalama kosinüs |
|---|---|---|
| es_anlam | 11 | 0,266 |
| ilgili | 23 | 0,398 |
| ilgisiz | 10 | 0,296 |
| morfoloji | 10 | 0,679 |
| zit | 6 | 0,388 |

Zıt anlamlı çiftlerin ortalama kosinüsü 0,388, eş anlamlılarınki 0,266, ilgisizlerinki 0,296. Zıtlar ilgisizlerden daha benzer görünüyor: embedding zıtlığı ayırt etmiyor (dağılımsal yöntemin bilinen sınırı); fark özelliklerinde KeNet gerekçesi budur.

## PCA

![pca](grafikler/embedding_pca.svg)
