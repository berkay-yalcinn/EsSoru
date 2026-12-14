# İş listesi

İşler yerel git'te yürütüldü, sonra https://github.com/berkay-yalcinn/EsSoru deposuna gönderildi. Her satır aynı numaralı bir GitHub issue'su; PR metni issue'ya yorum olarak eklendi ve `docs/pr/` altında duruyor. Dallar `main`'e yerelde ileri birleştirmeyle alındığı için GitHub'da PR açılmadı.
Dallar birbirinin üstüne kurulur (her dal bir öncekinden çıkar). Oluşturulma sırası: 1–11, 14, 15, 17, 12, 13, 16, 19, 20, 18; birleştirme bu sırayla yapılmalıdır. Hepsi bu sırayla `main`'e ileri birleştirmeyle (fast-forward) alındı; PR metinleri `docs/pr/N.md` içinde.

| No | Tür | Başlık | Dal | Durum |
|---|---|---|---|---|
| 1 | feat | Proje iskeleti, metin temizliği, yasak import denetimi, CI | feat/1-iskelet | main'e birleştirildi |
| 2 | feat | Veri indirme (SHA-256), temizlik, grup bazlı ayırma, sızıntı tablosu | feat/2-veri | main'e birleştirildi |
| 3 | feat | BPE tokenizer, sözlük boyutu karşılaştırması, morfem sınırı ölçümü | feat/3-bpe | main'e birleştirildi |
| 4 | feat | Skip-gram + negatif örnekleme + alt parça embedding, ızgara, analiz | feat/4-embedding | main'e birleştirildi |
| 5 | feat | TF-IDF ve soru vektörü seçenekleri | feat/5-soru-vektoru | main'e birleştirildi |
| 6 | feat | Çift özellikleri, veri artırma, LR/MLP, Platt, VE birleşimi, metrikler | feat/6-siniflandirici | main'e birleştirildi |
| 7 | feat | Değerlendirme, seçim kuralı, raporlar, run_all, demo | feat/7-degerlendirme | main'e birleştirildi |
| 8 | feat | Kural tabanlı Türkçe kök bulucu | feat/8-kok-bulucu | main'e birleştirildi |
| 9 | feat | KeNet zıt/eş anlam özellikleri | feat/9-kenet | main'e birleştirildi |
| 10 | feat | Kapsam ve kısaltma özelliği, kısaltılmış zor negatifler | feat/10-kapsam | main'e birleştirildi |
| 11 | feat | Varlık ve sayı farkı | feat/11-varlik-sayi | main'e birleştirildi |
| 12 | exp | Kelime hizalamalı model (decomposable attention) | exp/12-hizalama | main'e birleştirildi |
| 13 | exp | TQP kalıp eşdeğerliği ve eş anlamlı bağlam | exp/13-tqp-kalip | main'e birleştirildi |
| 14 | exp | Tohum varyansı | exp/14-tohum | main'e birleştirildi |
| 15 | docs | Hata analizi raporu | docs/15-hata-analizi | main'e birleştirildi |
| 16 | feat | Demo iyileştirmeleri | feat/16-demo | main'e birleştirildi |
| 17 | feat | Aktif öğrenme aday listesi (etiketleme ekipte) | feat/17-aktif-ogrenme | main'e birleştirildi |
| 18 | docs | Test kümesinde tek seferlik son değerlendirme | docs/18-test | main'e birleştirildi (test bir kez kullanıldı) |
| 19 | docs | Colab defteri | docs/19-colab | main'e birleştirildi |
| 20 | docs | README güncellemesi, zincir süresinin yeniden ölçümü, hafta 4 raporu | docs/20-son-belgeler | main'e birleştirildi |

NLI-TR ön eğitimi onay gerektirdiği için listeye alınmadı.
