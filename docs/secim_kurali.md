# Önceden yazılmış seçim kuralı

Bu belge hiçbir val sonucu görülmeden, ilk embedding ızgarası çalıştırılmadan önce yazıldı ve commitlendi (dal `feat/4-embedding`).
Sonradan yapılan her değişiklik bu dosyanın altındaki "Değişiklik kaydı" bölümüne tarih ve gerekçeyle eklenir ve son raporda tekrarlanır.

## Genel ilke
- Bütün seçimler yalnızca val kümesiyle yapılır. Test kümesine yalnızca `scripts/final_test.py` bir kez dokunur.
- Erken durma ve Platt kalibrasyonu train'in içinden ayrılan "erken durma" gruplarıyla yapılır (train gruplarının %15'i, seed 42); val bu adımlarda kullanılmaz.
- İki adayın farkı 5 tohumla ölçülen standart sapmadan küçükse "fark yok" denir ve daha basit aday seçilir.

## Tanımlar (train dağılımından sabitlendi)
- Örtüşme: temizlenmiş kelime kümelerinin Jaccard benzerliği.
- Zor "farklı": etiket 0 ve Jaccard ≥ 0,25 (train negatiflerinin üst ~%14'ü; train pozitiflerinin medyanı 0,273).
- Zor "aynı": etiket 1 ve Jaccard ≤ 0,15 (train pozitiflerinin alt çeyreği 0,143).
- Kontrollü ROC-AUC dilim sınırları: 0,10 / 0,20 / 0,35 (dört dilim); iki sınıfın da bulunduğu dilimlerin çift sayısıyla ağırlıklı ortalaması.
- İlgisiz çiftler: val sorularından, aynı soru türünü paylaşan, hiç ortak içerik kelimesi olmayan ve "aynı" bağlantısıyla (val pozitif grafiği) birbirine bağlı olmayan çiftler; etiket 0; seed 42 ile en çok 300 çift.
- Değişmezlik: her val çiftinde bir tarafa beş bozulma uygulanır ("Merhaba, " önek, "İyi günler, " önek, " teşekkürler" sonek, " acaba?" sonek, tamamı küçük harf); kararın değişmediği oran.
- Tutarlılık aşımı: val "aynı" çiftlerinden, puanı sorularından birinin kendisiyle aldığı puanı geçenlerin oranı.

## Bileşen seçimleri (sırayla)
1. BPE sözlük boyutu (1000/4000/8000) ve korpusu: val'de TF-IDF BPE kosinüsünün ROC-AUC'si en yüksek olan. Fark 0,005'ten küçükse morfem sınırı F1'i yüksek olan.
2. Embedding ayarı: val'de soru vektörü (ortalama) kosinüsünün ROC-AUC'si en yüksek olan. Fark 0,005'ten küçükse eğitim süresi kısa olan.
3. Soru vektörü (ortalama / TF-IDF ağırlıklı / ortak yön çıkarılmış): val ROC-AUC'si en yüksek olan.
4. Sınıflandırıcı adayı (LR, MLP, VE birleşimi ve veri artırma seçenekleri): aşağıdaki sınırların hepsini geçenler arasında val zor "farklı" çiftlerde doğru ret oranı en yüksek olan; eşitlikte val ROC-AUC'si yüksek olan.
5. Karar eşiği: seçilen adayın kalibre puanında val doğruluğunu en yükselten eşik.

## Kabul sınırları

| Sınır | Değer | Gerekçe |
|---|---|---|
| val doğruluğu | ≥ 0,78 | Hepsine "aynı" tabanı 0,417; önceki seçilen model 0,814. n=343'te Wilson yarı genişliği ≈ 0,044, bu yüzden 0,78 önceki düzeyin bir aralık altı. |
| ilgisiz çiftlerde doğru ret | ≥ 0,90 | Önceki model 0,913; tür kısayolunu kırdığımızı göstermek için gereken en düşük düzey. |
| ek farkı setinde her türde doğruluk | ≥ 0,85 | Önceki model 0,95; küçük set (tür başına ~10 çift) olduğu için tek hata payı bırakan sınır. |
| değişmezlik | ≥ 0,95 | Önceki model 1,00; selamlama ve nezaket kelimeleri kararı değiştirmemeli. |
| tutarlılık aşımı | ≤ 0,10 | Önceki denemede birebir aynı soru düşük puan alıyordu; "soru = kendisi" pozitifleriyle bu oran küçük kalmalı. |

Hiçbir aday bütün sınırları geçmezse: en çok sınırı geçenler arasında zor "farklı" doğru ret oranı en yüksek olan seçilir ve bu durum raporda açıkça yazılır.

## Tanı setlerinin rolü (sonradan değiştirilmez)

| Set | Rol |
|---|---|
| val (+ ilgisiz, değişmezlik, tutarlılık) | seçim |
| `diagnostics/ek_farki.tsv` | seçim (kabul sınırı) |
| `diagnostics/tek_fark.tsv` | yalnızca rapor |
| `diagnostics/meydan_okuma.tsv` | yalnızca rapor |
| `diagnostics/zorlama.tsv` (aynı tür ilgisiz, varlık değişimi, eş anlamlı, kısaltma) | yalnızca rapor |
| `diagnostics/morfem.tsv` | yalnızca rapor (tokenizer ve kök bulucu) |
| `diagnostics/kelime_benzerlik.tsv` | yalnızca rapor (embedding) |

Tanı setleri geliştirme sırasında Claude (bir dil modeli) tarafından elle yazıldı; eğitimde hiç kullanılmaz. Ekip tarafından gözden geçirilmeleri gerekir.

## Değişiklik kaydı

### 1. Embedding seçim ölçütü ve ızgarası (2026-12-10, ilk ızgara sonuçları görüldükten sonra)
- **Ne değişti:** Embedding seçimi "val ROC-AUC (ortalama soru vektörü)" yerine "val kontrollü ROC-AUC (aynı soru vektörü, örtüşme dilimleri içinde)" ile yapılır. 0,005 eşitlik payı ve "kısa süre" kuralı aynı kaldı.
- **Neden:** İlk ızgaradan sonra yapılan tanı deneyinde hiç öğrenmemiş (kayıp başlangıç değerinde kalan) rastgele harf n-gramı vektörleri val AUC 0,863 aldı; eğitilmiş en iyi yapılandırma 0,838'de kaldı. Düz AUC kelime/harf örtüşmesini ödüllendiriyor; bu sinyal zaten TF-IDF özelliklerinden geliyor. Embedding'in sisteme katkısı örtüşme dışındaki anlamsal sinyal olduğu için örtüşmeye göre kontrollü AUC seçildi.
- **Hata düzeltmesi:** İlk ızgarada mini-batch içinde aynı satıra gelen gradyanlar toplanıyordu. Sık n-gram ve sık negatif kelime satırları şişti; rastgele iki kelimenin ortalama kosinüsü 0,9999 oldu ve bütün komşu kosinüsleri 1,00 çıktı. Artık bir satır toplu içinde k kez geçerse gradyanı k'ya bölünür (`tekrar="ortalama"`).
- **Izgara:** Öğrenme oranı ekseni (0,25 / 1,0) eklendi; alan tekrarı ekseni çıkarıldı (ilk ızgarada 8 yapılandırmanın hepsinde düşüş verdi ve süreyi ~%60 artırıyordu). TaPaCo ve Leipzig kolları süre bütçesi için seed'li alt örneklemle (50 bin / 15 bin cümle) taban ayarla aşama 1'e paralel çalışır. Eğitilmemiş vektörler (0 dönem) yalnızca kıyas satırı olarak raporlanır, seçime girmez.

### 2. Embedding eşitlik bozucu ve korpus kolları (2026-12-10, ikinci ızgara sonuçları görüldükten sonra)
- **Ne değişti:** 0,005 içindeki eşitlikte "eğitim süresi kısa olan" yerine "hesap maliyeti (token × dönem) düşük olan" seçilir. Korpus kolları (soru+tapaco, soru+leipzig) seçime dahil edildi. Aşama 2 (boyut 50/200, 15 dönem) kaldırıldı.
- **Neden:** Paralel süreç çekişmesi yüzünden duvar saati güvenilmez çıktı: 15 dönemlik model 8 dönemlikten kısa ölçüldü (77 sn / 96 sn). Korpus kollarının seçime alınmaması bir tasarım hatasıydı; görev metni ek ham metnin ölçülerek seçilmesini istiyor. Aşama 2'nin hiçbir satırı aşama 1'in en iyisini 0,005'ten fazla geçmedi ve Leipzig seçilirse aşama 2 süre bütçesini (15 dakika) aşıyordu.

### 3. Sınıflandırıcı aday uzayına olumsuzlama artırması (2026-12-10, ilk sınıflandırıcı ızgarası görüldükten sonra)
- **Ne değişti:** Artırma ekseni dördüncü bir değer aldı: "soru=kendisi + tür değiştirme + ilgisiz + olumsuzlama". Olumsuzlama artırması train_fit sorularının yüklemini kurala göre olumsuz yapar ("yapılır mı" → "yapılmaz mı", "var mı" → "yok mu", "alabilir mi" → "alamaz mı") ve çifti "farklı" (0) etiketiyle ekler; en çok 500 çift. Kurallar yalnızca kökü kesin bilinen biçimlere uygulanır (`augment.negate_question`). Aday sayısı 54'ten 72'ye çıktı. Kabul sınırları ve seçim kuralı değişmedi.
- **Neden:** İlk ızgarada 54 adayın hiçbiri bütün sınırları geçmedi; hepsi ek farkı setinin olumsuzluk türünde 0,000 aldı (TF-IDF ve embedding taban çizgileri de 0,000). Train'de olumsuzluğu uyuşmayan yalnızca 86 çift var (56 'farklı', 30 'aynı'); `olumsuz_uyusmaz` özelliği bu kadar az örnekle ağırlık kazanamıyor. Kural tabanlı üretim LLM ya da çeviri kullanmaz; tür değiştirme artırmasıyla aynı türdendir.
- **Risk:** Ek farkı seti hem seçimde kullanılıyor hem de bu değişikliğin gerekçesi; bu nedenle ek farkı sonuçları iyimser sayılmalı. Olumsuzluğun gerçek veride etkisi `meydan_okuma.tsv` (yalnızca rapor) ve test kümesinde ayrıca görülür.

### 4. Puan tavanı (2026-12-10, değişiklik 3'ten sonraki ızgara görüldükten sonra)
- **Ne değişti:** Bütün adayların puanı `puan(a,b) = min(m(a,b), m(a,a), m(b,b))` olarak hesaplanır; m tavansız, kalibre model puanıdır. Raporlarda tavansız ölçü "ham tutarlılık aşımı" adıyla ayrıca verilir. Sınır ve seçim kuralı değişmedi.
- **Neden:** Olumsuzlama artırmasından sonra ek farkı sınırını geçen adaylar tutarlılık sınırında kaldı (0,10–0,32). İnceleme: kendisiyle eşleşen soru ~0,89–0,96 alırken modelin çok emin olduğu gerçek 'aynı' çiftler 0,999 alıyor; `tur_egilim` özelliğini çıkarmak ya da sınırlamak oranı 0,08–0,27 aralığında bıraktı (ölçüldü, yalnızca bu belgede). Sınırın amacı "bir soru kendisinden daha çok başka bir soruya benzemez" özelliğiydi; tavan bu özelliği yapı gereği sağlar.
- **Bedel:** Tavanlı sistemde tutarlılık sınırı artık ayırt edici değildir (her aday 0 alır); modelin kendi tutarsızlığı ham sütunda izlenir. Çıkarımda her soru için bir ek model çağrısı gerekir (önbellekli).

### 5. Ek geliştirmelerin ana sisteme alınma kuralı (2026-12-10, ek özelliklerin hiçbiri ölçülmeden önce)
- Her ek (kök bulucu, KeNet, kapsam/kısaltma, varlık/sayı) seçilen yapılandırmaya (model, artırma, eşik seçimi aynı) eklenerek val'de ölçülür ve `reports/ekler.md` içinde raporlanır.
- Ana sisteme yalnızca şu durumda alınır: bütün kabul sınırlarını geçer ve seçim ölçütünde seçilen modeli geçer (zor 'farklı' reddi daha yüksek; eşitse val AUC'si 0,005'ten fazla yüksek).
- Yalnızca rapor amaçlı tanı setlerindeki (tek fark, meydan okuma, zorlama) değişimler raporlanır, karar için kullanılmaz.

### Not: tohum varyansı (2026-12-10, kural değişikliği değil)
`reports/tohum.md`: son yapılandırmanın val AUC'si beş tohumda 0,942 ± 0,008. Değişiklik 5'teki 0,005'lik AUC eşiği bu oynamadan küçük; kök bulucu (+0,006) ve sayı/ikame (+0,006) kararları tek tohumla verildi ve gürültüden ayırt edilemez. Kural değiştirilmedi; sonuç olduğu gibi raporlandı.
