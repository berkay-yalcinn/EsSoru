# Değerlendirme (val)

Val: 343 çift (143 'aynı'). Bütün eşikler val doğruluğuna göre seçildi; bu nedenle val doğrulukları iyimserdir, tarafsız ölçüm test raporundadır. Aralıklar: doğruluk için Wilson, AUC için 1000 örnekli bootstrap (%95).

## Yöntemler

| Yöntem | Eşik | Doğruluk [%95] | P | R | F1 | ROC-AUC [%95] | Kontrollü AUC |
|---|---|---|---|---|---|---|---|
| hepsine 'aynı' | 1,000 | 0,583 [0,530–0,634] | 0,000 | 0,000 | 0,000 | 0,500 [0,500–0,500] | 0,500 |
| TF-IDF kelime | 0,187 | 0,860 [0,819–0,893] | 0,874 | 0,776 | 0,822 | 0,894 [0,856–0,928] | 0,689 |
| TF-IDF BPE | 0,232 | 0,904 [0,868–0,931] | 0,877 | 0,895 | 0,886 | 0,944 [0,917–0,969] | 0,842 |
| embedding kosinüs (tfidf_pc) | 0,329 | 0,848 [0,807–0,882] | 0,776 | 0,895 | 0,831 | 0,914 [0,883–0,941] | 0,820 |
| en iyi LR (LR | temel | artırma: yok) | 0,685 | 0,840 [0,797–0,875] | 0,824 | 0,783 | 0,803 | 0,914 [0,884–0,941] | 0,846 |
| **seçilen: MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz + kök bulucu** | 0,270 | 0,904 [0,868–0,931] | 0,835 | 0,958 | 0,893 | 0,942 [0,916–0,966] | 0,826 |

**Ölçülen gözlemler:**

- En iyi tek ölçü TF-IDF BPE: AUC 0,944; seçilen 0,942. %95 aralıkları örtüşüyor; fark bu val boyutuyla ayırt edilemiyor.
- Doğrulukta seçilen 0,904, TF-IDF BPE 0,904.
- En yüksek örtüşme diliminde (≥ 0,35, n=40) seçilen 0,368, TF-IDF BPE 0,771: seçilen bu dilimde açıkça daha zayıf.
- Zor 'farklı' kümesi yalnızca 7 çift; bu ölçüdeki farklar aralıklarıyla birlikte okunmalı.

![auc](grafikler/degerlendirme_auc.svg)

## Örtüşmeye göre kontrollü AUC (dilim içi)

| Yöntem | < 0,10 | 0,10–0,20 | 0,20–0,35 | ≥ 0,35 |
|---|---|---|---|---|
| hepsine 'aynı' | 0,500 (n=187) | 0,500 (n=54) | 0,500 (n=62) | 0,500 (n=40) |
| TF-IDF kelime | 0,701 (n=187) | 0,620 (n=54) | 0,715 (n=62) | 0,688 (n=40) |
| TF-IDF BPE | 0,867 (n=187) | 0,904 (n=54) | 0,758 (n=62) | 0,771 (n=40) |
| embedding kosinüs (tfidf_pc) | 0,911 (n=187) | 0,753 (n=54) | 0,678 (n=62) | 0,708 (n=40) |
| en iyi LR | 0,897 (n=187) | 0,897 (n=54) | 0,742 (n=62) | 0,705 (n=40) |
| seçilen | 0,926 (n=187) | 0,887 (n=54) | 0,767 (n=62) | 0,368 (n=40) |

## Zor çiftler ve kısayol denetimleri

Zor 'farklı': etiket 0 ve Jaccard ≥ 0,25; zor 'aynı': etiket 1 ve Jaccard ≤ 0,15; ilgisiz: val sorularından aynı türde, ortak içerik kelimesi olmayan, 'aynı' bağıyla bağlı olmayan çiftler.

| Yöntem | Zor 'farklı' doğru ret | Zor 'aynı' doğru kabul | İlgisiz doğru ret | Değişmezlik | Tutarlılık aşımı | Ham tutarlılık aşımı |
|---|---|---|---|---|---|---|
| hepsine 'aynı' | 1,000 [0,646–1,000] (n=7) | 0,000 [0,000–0,077] (n=46) | 1,000 [0,987–1,000] (n=300) | 1,000 | 0,000 | 0,000 |
| TF-IDF kelime | 0,143 [0,026–0,513] (n=7) | 0,457 [0,322–0,598] (n=46) | 0,970 [0,944–0,984] (n=300) | 0,983 | 0,000 | 0,000 |
| TF-IDF BPE | 0,000 [0,000–0,354] (n=7) | 0,761 [0,621–0,861] (n=46) | 0,990 [0,971–0,997] (n=300) | 0,965 | 0,000 | 0,000 |
| embedding kosinüs (tfidf_pc) | 0,286 [0,082–0,641] (n=7) | 0,739 [0,597–0,844] (n=46) | 0,873 [0,831–0,906] (n=300) | 0,925 | 0,000 | 0,000 |
| en iyi LR | 0,143 [0,026–0,513] (n=7) | 0,674 [0,530–0,791] (n=46) | 0,993 [0,976–0,998] (n=300) | 1,000 | 0,000 | 0,385 |
| seçilen | 0,000 [0,000–0,354] (n=7) | 0,891 [0,770–0,953] (n=46) | 0,973 [0,948–0,986] (n=300) | 1,000 | 0,000 | 0,140 |

## Değişmezlik ayrıntısı (seçilen)

| Bozulma | Kararın değişmediği oran |
|---|---|
| 'Merhaba,' önek | 1,000 |
| 'İyi günler,' önek | 1,000 |
| 'teşekkürler' sonek | 1,000 |
| 'acaba?' sonek | 1,000 |
| küçük harf | 1,000 |

## Kalibrasyon (seçilen, val)

| Dilim | Çift | Ortalama tahmin | Gerçek 'aynı' oranı |
|---|---|---|---|
| 0,0–0,1 | 138 | 0,037 | 0,029 |
| 0,1–0,2 | 29 | 0,147 | 0,034 |
| 0,2–0,3 | 18 | 0,248 | 0,333 |
| 0,3–0,4 | 10 | 0,348 | 0,700 |
| 0,4–0,5 | 6 | 0,465 | 0,500 |
| 0,5–0,6 | 17 | 0,537 | 0,588 |
| 0,6–0,7 | 12 | 0,659 | 0,833 |
| 0,7–0,8 | 18 | 0,750 | 0,889 |
| 0,8–0,9 | 28 | 0,856 | 0,893 |
| 0,9–1,0 | 67 | 0,949 | 0,910 |

Beklenen kalibrasyon hatası (ECE): 0,055.

![kalibrasyon](grafikler/kalibrasyon.svg)

## Tanı setleri

Tanı setleri Claude tarafından elle yazıldı; eğitimde kullanılmaz. Rolleri önceden sabitlendi.

### ek_farki.tsv (seçim, 40 çift)

| Tür | n | seçilen | TF-IDF kelime | TF-IDF BPE | embedding kosinüs (tfidf_pc) |
|---|---|---|---|---|---|
| cogul_iyelik | 10 | 1,000 | 1,000 | 1,000 | 1,000 |
| durum | 10 | 1,000 | 0,600 | 1,000 | 1,000 |
| kisi | 10 | 1,000 | 1,000 | 1,000 | 1,000 |
| olumsuzluk | 10 | 1,000 | 0,000 | 0,000 | 0,000 |

### tek_fark.tsv (yalnızca rapor, 30 çift)

| Tür | n | seçilen | TF-IDF kelime | TF-IDF BPE | embedding kosinüs (tfidf_pc) |
|---|---|---|---|---|---|
| es_anlamli_kelime | 6 | 1,000 | 1,000 | 1,000 | 1,000 |
| fiil_degisimi | 8 | 0,000 | 0,125 | 0,000 | 0,125 |
| sayi | 4 | 0,250 | 0,000 | 0,000 | 0,000 |
| soru_kelimesi | 6 | 0,833 | 0,000 | 0,167 | 0,167 |
| varlik_degisimi | 6 | 0,167 | 0,000 | 0,000 | 0,000 |

### meydan_okuma.tsv (yalnızca rapor, 24 çift)

| Tür | n | seçilen | TF-IDF kelime | TF-IDF BPE | embedding kosinüs (tfidf_pc) |
|---|---|---|---|---|---|
| az_ortusen_es | 8 | 0,250 | 0,250 | 0,125 | 0,500 |
| cok_ortusen_farkli | 8 | 0,500 | 0,000 | 0,000 | 0,000 |
| kisaltma | 4 | 0,000 | 0,000 | 0,000 | 0,000 |
| olumsuzluk | 4 | 0,750 | 0,250 | 0,000 | 0,000 |

### zorlama.tsv (yalnızca rapor, 34 çift)

| Tür | n | seçilen | TF-IDF kelime | TF-IDF BPE | embedding kosinüs (tfidf_pc) |
|---|---|---|---|---|---|
| ayni_tur_ilgisiz | 10 | 0,900 | 0,800 | 1,000 | 0,900 |
| es_anlamli | 8 | 0,375 | 0,250 | 0,375 | 0,500 |
| kisaltma | 8 | 0,000 | 0,125 | 0,125 | 0,000 |
| varlik_degisimi | 8 | 0,000 | 0,000 | 0,000 | 0,000 |

## Kısaltma (çözülmedi olarak izleniyor)

| Kısa girdi | Tam soru | Puan | Karar |
|---|---|---|---|
| burs | Burs başvurusu nereye yapılır? | 0,946 | aynı |
| burs | Burs ne zaman yatar? | 0,735 | aynı |
| yurt | Yurt başvurusu nasıl yapılır? | 0,968 | aynı |
| kütüphane | Kütüphane kaçta açılıyor? | 0,873 | aynı |
| sınav | Sınav sonuçları ne zaman açıklanır? | 0,880 | aynı |
| erasmus | Erasmus bursu ne kadar? | 0,968 | aynı |
| staj | Staj zorunlu mu? | 0,968 | aynı |
| ücret | Okul ücreti ne kadar? | 0,925 | aynı |
| burs | Burs başvurusu nereye yapılır? | 0,946 | aynı |
| yurt | Yurt ücretleri ne kadar? | 0,933 | aynı |
| kütüphane | Kütüphane kaçta kapanıyor? | 0,856 | aynı |
| erasmus başvurusu | Erasmus başvurusu için not ortalaması kaç olmalı? | 0,958 | aynı |

## Hata örnekleri (seçilen, val)

| Tür | Soru A | Soru B | Puan |
|---|---|---|---|
| yanlış 'aynı' | Kulüp olarak kampüs dışında etkinlik düzenlemek için ne yapmalıyız? | Kulüp olarak kampüste etkinlik düzenlemek istersek ne yapmalıyız? | 0,985 |
| yanlış 'aynı' | Erasmus gibi uluslararası programlardan sonra ders sayım işlemlerini nasıl yapabilirim ? | Erasmus gibi uluslararası programlar hakkında detaylı bilgiyi nasıl alabilrim ? | 0,982 |
| yanlış 'aynı' | Kulüp olarak kampüs dışında etkinlik düzenlemek için ne yapmalıyız? | Kulüp olarak kampüste stant açmak için ne yapmalıyız? | 0,976 |
| yanlış 'aynı' | Kariyer Merkezi’nden hangi hizmetleri alabilirim? | Kariyer Merkezi’nin sunduğu hizmetler ücretli midir? | 0,951 |
| yanlış 'aynı' | Birden fazla kulübe üye olabilir miyim? | Bir kulübe nasıl üye olabilirim? | 0,945 |
| yanlış 'aynı' | Kulüp olarak kampüste etkinlik düzenlemek istersek ne yapmalıyız? | Kulüp olarak kampüste stant açmak için ne yapmalıyız? | 0,941 |
| yanlış 'aynı' | Yeni bir kulüp nasıl kurabilirim? | Bir kulübe nasıl üye olabilirim? | 0,877 |
| yanlış 'aynı' | Ben engelli bir öğrenciyim. Kampüse ulaşımım için Üniversite’den destek alabilir miyim? | Ben engelli bir öğrenciyim. Sınavlar ve derslerde nasıl bir destek alabilirim? | 0,835 |
| yanlış 'farklı' | Kaç adet kampüs bulunmaktadır? | Kampüslerinizi öğrenebilir miyim? | 0,055 |
| yanlış 'farklı' | Üniversiteniz de sağlık hizmeti nerede verilmekte ? | Bilgi de ilk yardım var mı ? | 0,072 |
| yanlış 'farklı' | Şehir dışından geliyorum. Üniversite barınma sağlıyor mu ? | Üniversitenin yakınlarında yurt var mı? | 0,088 |
| yanlış 'farklı' | Okulun yönergelerine nasıl ulaşırım ? | Yönergeler hakkında detaylı bilgi alabilir miyim ? | 0,094 |
| yanlış 'farklı' | Başarı sıramı nasıl öğrenebilirim? | başarı sıramı nereden öğrenebilirim | 0,113 |
| yanlış 'farklı' | Okulun yönergelerine nasıl ulaşırım ? | Bilginin yönergelerini öğrenebilir miyim ? | 0,253 |
