# Hata analizi (val)

Son model: MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz + kök bulucu, sayı ve ikame. Eşik 0,240 (val'de seçildi). 343 çiftte 29 yanlış 'aynı', 6 yanlış 'farklı'. Kategoriler otomatik ölçülür; bir çift birden çok kategoriye girebilir.

| Kategori | Çift | Yanlış 'aynı' | Yanlış 'farklı' | Hata oranı |
|---|---|---|---|---|
| olumsuzluk uyuşmuyor | 9 | 5 | 0 | 0,556 |
| örtüşme ≥ 0,35 | 40 | 4 | 1 | 0,125 |
| aynı soru türü | 125 | 13 | 2 | 0,120 |
| örtüşme 0,10–0,35 | 116 | 12 | 1 | 0,112 |
| farklı soru türü | 218 | 16 | 4 | 0,092 |
| örtüşme < 0,10 | 187 | 13 | 4 | 0,091 |
| türü belirsiz (diğer) | 35 | 3 | 0 | 0,086 |
| bir taraf en çok 1 içerik kelimesi | 13 | 1 | 0 | 0,077 |
| ortak içerik kelimesi yok | 183 | 7 | 5 | 0,066 |
| sayı içeriyor | 21 | 1 | 0 | 0,048 |
| tek içerik kelimesi farklı | 14 | 0 | 0 | 0,000 |

Olumsuzluğu uyuşmayan çiftlerde olumsuz algılanan farklı soru sayısı: 1. Algılanan sorular (olumsuzluk algılayıcısının doğru çalışıp çalışmadığı buradan okunur):

- Öğrenci değil  mezunum. Kariyer Merkezi’nden ben de faydalanabilir miyim?

## Hataların gruplara dağılımı

Val 8 gruptan oluşur (çiftlerle bağlı sorular tek grup). Hataların az sayıda gruba yığılması, ölçülerin birkaç konuya bağlı olduğunu gösterir.

| Grup | Hata |
|---|---|
| aynı üniversiteden olmayanlar kariyer merkezindeki etkinliklere katılabilir mi | 11 |
| bilgi de ikinci öğrenim var mı | 10 |
| ben engelli bir öğrenciyim kampüse ulaşımım için üniversiteden destek alabilir miyim | 6 |
| bir kulübe kayıtlıyken başka kulübe kayıt yaptırabilirmiyim | 5 |
| başarı sıramı nasıl öğrenebilirim | 1 |
| bilginin yönergelerini öğrenebilir miyim | 1 |
| ders saydırma işlemi erasmustan sonra nasıl oluyor | 1 |

## Yanlış 'aynı' (en yüksek puanlı)

| Soru A | Soru B | Puan | Kategoriler |
|---|---|---|---|
| Kulüp olarak kampüs dışında etkinlik düzenlemek için ne yapmalıyız? | Kulüp olarak kampüste etkinlik düzenlemek istersek ne yapmalıyız? | 0,993 | örtüşme ≥ 0,35, aynı soru türü |
| Erasmus gibi uluslararası programlardan sonra ders sayım işlemlerini nasıl yapabilirim ? | Erasmus gibi uluslararası programlar hakkında detaylı bilgiyi nasıl alabilrim ? | 0,972 | örtüşme 0,10–0,35, aynı soru türü |
| Kulüp olarak kampüs dışında etkinlik düzenlemek için ne yapmalıyız? | Kulüp olarak kampüste stant açmak için ne yapmalıyız? | 0,965 | örtüşme ≥ 0,35, aynı soru türü |
| Kariyer Merkezi’nden hangi hizmetleri alabilirim? | Kariyer Merkezi’nin sunduğu hizmetler ücretli midir? | 0,936 | örtüşme 0,10–0,35, farklı soru türü |
| Kulüp olarak kampüste etkinlik düzenlemek istersek ne yapmalıyız? | Kulüp olarak kampüste stant açmak için ne yapmalıyız? | 0,918 | örtüşme ≥ 0,35, aynı soru türü |
| Birden fazla kulübe üye olabilir miyim? | Bir kulübe nasıl üye olabilirim? | 0,888 | örtüşme 0,10–0,35, farklı soru türü |
| Yeni bir kulüp nasıl kurabilirim? | Bir kulübe nasıl üye olabilirim? | 0,825 | örtüşme 0,10–0,35, aynı soru türü, ortak içerik kelimesi yok |
| Üniversiteniz de engellilerin destek alabileceği birim var mı ? | Engelli Öğrenci Birimi hangi konularda destek sağlamaktadır? | 0,822 | örtüşme < 0,10, farklı soru türü |
| Ben engelli bir öğrenciyim. Kampüse ulaşımım için Üniversite’den destek alabilir miyim? | Ben engelli bir öğrenciyim. Sınavlar ve derslerde nasıl bir destek alabilirim? | 0,771 | örtüşme 0,10–0,35, farklı soru türü |
| Üniversiteniz de engellilerin destek alabileceği birim var mı ? | Ben engelli bir öğrenciyim. Kampüse ulaşımım için Üniversite’den destek alabilir miyim? | 0,763 | örtüşme < 0,10, aynı soru türü |

## Yanlış 'farklı' (en düşük puanlı)

| Soru A | Soru B | Puan | Kategoriler |
|---|---|---|---|
| Kaç adet kampüs bulunmaktadır? | Kampüslerinizi öğrenebilir miyim? | 0,060 | örtüşme < 0,10, farklı soru türü, ortak içerik kelimesi yok |
| Üniversiteniz de sağlık hizmeti nerede verilmekte ? | Bilgi de ilk yardım var mı ? | 0,075 | örtüşme < 0,10, farklı soru türü, ortak içerik kelimesi yok |
| Okulun yönergelerine nasıl ulaşırım ? | Yönergeler hakkında detaylı bilgi alabilir miyim ? | 0,096 | örtüşme < 0,10, farklı soru türü, ortak içerik kelimesi yok |
| Şehir dışından geliyorum. Üniversite barınma sağlıyor mu ? | Üniversitenin yakınlarında yurt var mı? | 0,098 | örtüşme < 0,10, aynı soru türü, ortak içerik kelimesi yok |
| Başarı sıramı nasıl öğrenebilirim? | başarı sıramı nereden öğrenebilirim | 0,209 | örtüşme ≥ 0,35, farklı soru türü |
| Üniversiteniz de sağlık hizmeti var mı ? | Bilgi de ilk yardım var mı ? | 0,229 | örtüşme 0,10–0,35, aynı soru türü, ortak içerik kelimesi yok |
