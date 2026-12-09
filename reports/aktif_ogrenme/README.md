# Aktif öğrenme aday listesi

Havuz: aynı gruptaki ya da ortak içerik kelimesi olan, etiketlenmemiş train soru çiftleri (39.656 çift). Val ve test sorularına dokunulmadı. Son model (MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz + kök bulucu, sayı ve ikame) her çifti puanladı; eşiğe (0,240) en yakın olanlardan başlayıp her soruyu en çok 2 kez kullanarak 150 aday seçildi: `reports/aktif_ogrenme/adaylar.tsv`.

**Etiketleme ekipte yapılacak**; `etiket` sütunu boş bırakıldı (1 = aynı, 0 = farklı). Etiketlenen çiftler train'e eklenirse zincir yeniden çalıştırılmalı ve değişiklik `docs/secim_kurali.md` içinde belgelenmelidir.

## Havuzun puan dağılımı

| Puan dilimi | Çift |
|---|---|
| 0,0–0,1 | 23.166 |
| 0,1–0,2 | 6.055 |
| 0,2–0,3 | 2.901 |
| 0,3–0,4 | 1.748 |
| 0,4–0,5 | 1.282 |
| 0,5–0,6 | 1.010 |
| 0,6–0,7 | 792 |
| 0,7–0,8 | 745 |
| 0,8–0,9 | 776 |
| 0,9–1,0 | 1.181 |

## İlk 15 aday

| Soru A | Soru B | Puan |
|---|---|---|
| Hazırlık notlarım genel not ortalama mı etkiliyor mu ? | Hazırlık okuyorum ama kurlardan geçemiyorum türkçe bölüme geçebilir miyim ? | 0,240 |
| Başka üniversite de hazırlık okudum bilete girmeme gerek var mı? | Hazırlık okurken iptal edip türkçe bölüme geçme hakkım var mı ? | 0,240 |
| Burs ödemeleri ne zaman ve nereye yapılmaktadır ? | Yetenek ve Kariyer Gelişimi Atölyelerinde ne yapılmaktadır ? | 0,240 |
| Ders kaydı mı onaylatmam gerekiyor mu nasıl onaylatabilirim? | ders kayıt süreci nasıl oluyor | 0,240 |
| Askerliğimi erteleme süresini kaçırdım ne yapabilirim ? | Ders kaydımı nasıl yapabilirim? | 0,240 |
| Dersten çekilme işlemleri nasıl yapılır ? | ders kaydımı yapamadım ne yapmam gerekiyor | 0,240 |
| Kitap kırtasiye satışına nasıl giderim ? | Kütüphanelerarası ödünç verme yoluyla (ILL) nasıl kitap getirtebilirim? | 0,240 |
| Adres ve/veya iletişim bilgilerimde değişiklik oldu. Ne yapmalıyım? | Uygulamalı bilimler yüksek okulu iletişim bilgilerini almak istiyorum | 0,240 |
| Aldığım bir dersten nasıl ve ne zamana kadar çekilebilirim (withdrawal)? | bir dersin önkoşulunu sağlamadığımda ne yapmam gerekir | 0,240 |
| Başka biri belgelerimi alabilir mi ? | Öğrenci İşleri ofisinden hangi belgeleri alabilirim? | 0,240 |
| İletişim fakültesi iletişim bilgilerini nereden alabilirim ? | Şifremi kaybettim nasıl alabilirim? | 0,240 |
| Hazırlıkta 5. kurda kaldım bilete girebilirmiyim okulum uzayacak mı? | Hazırlıkta kaç dönem var ? | 0,240 |
| Eğitim ödemelerini nereden yapabilirim ? | Hangi anlaşmalı kartlar ile ödeme yapabilirim? | 0,240 |
| Hazırlıkta 5. kurda kaldım bilete girebilirmiyim okulum uzayacak mı? | Hazırlıkta devamsızlık yaparsam kalırmıyım? | 0,240 |
| Bilgi talentden danışmanlık başvurusunu nasıl alırım ? | bilgi talent ne konularda yardımcı olabilir ? | 0,240 |
