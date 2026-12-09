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
(henüz yok)
