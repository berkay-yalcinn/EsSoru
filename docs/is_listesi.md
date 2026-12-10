# İş listesi (yerel issue kaydı)

Depo şimdilik yalnızca yerelde. Her satır bir GitHub issue'su olarak açılmak üzere yazıldı; dal adı ve PR metni `docs/pr/` altında.
Dallar birbirinin üstüne kurulur (her dal bir öncekinden çıkar). Oluşturulma sırası: 1–11, 14, 15, 17, 12, 13, 16, 19, 20, 18; birleştirme bu sırayla yapılmalıdır. "Dal hazır": testler geçiyor, PR metni `docs/pr/N.md` içinde; henüz `main`'e birleştirilmedi.

| No | Tür | Başlık | Dal | Durum |
|---|---|---|---|---|
| 1 | feat | Proje iskeleti, metin temizliği, yasak import denetimi, CI | feat/1-iskelet | dal hazır, PR metni yazıldı |
| 2 | feat | Veri indirme (SHA-256), temizlik, grup bazlı ayırma, sızıntı tablosu | feat/2-veri | dal hazır, PR metni yazıldı |
| 3 | feat | BPE tokenizer, sözlük boyutu karşılaştırması, morfem sınırı ölçümü | feat/3-bpe | dal hazır, PR metni yazıldı |
| 4 | feat | Skip-gram + negatif örnekleme + alt parça embedding, ızgara, analiz | feat/4-embedding | dal hazır, PR metni yazıldı |
| 5 | feat | TF-IDF ve soru vektörü seçenekleri | feat/5-soru-vektoru | dal hazır, PR metni yazıldı |
| 6 | feat | Çift özellikleri, veri artırma, LR/MLP, Platt, VE birleşimi, metrikler | feat/6-siniflandirici | dal hazır, PR metni yazıldı |
| 7 | feat | Değerlendirme, seçim kuralı, raporlar, run_all, demo | feat/7-degerlendirme | dal hazır, PR metni yazıldı |
| 8 | feat | Kural tabanlı Türkçe kök bulucu | feat/8-kok-bulucu | dal hazır, PR metni yazıldı |
| 9 | feat | KeNet zıt/eş anlam özellikleri | feat/9-kenet | dal hazır, PR metni yazıldı |
| 10 | feat | Kapsam ve kısaltma özelliği, kısaltılmış zor negatifler | feat/10-kapsam | dal hazır, PR metni yazıldı |
| 11 | feat | Varlık ve sayı farkı | feat/11-varlik-sayi | dal hazır, PR metni yazıldı |
| 12 | exp | Kelime hizalamalı model (decomposable attention) | exp/12-hizalama | dal hazır, PR metni yazıldı |
| 13 | exp | TQP kalıp eşdeğerliği ve eş anlamlı bağlam | exp/13-tqp-kalip | dal hazır, PR metni yazıldı |
| 14 | exp | Tohum varyansı | exp/14-tohum | dal hazır, PR metni yazıldı |
| 15 | docs | Hata analizi raporu | docs/15-hata-analizi | dal hazır, PR metni yazıldı |
| 16 | feat | Demo iyileştirmeleri | feat/16-demo | dal hazır, PR metni yazıldı |
| 17 | feat | Aktif öğrenme aday listesi (etiketleme ekipte) | feat/17-aktif-ogrenme | dal hazır, PR metni yazıldı |
| 18 | docs | Test kümesinde tek seferlik son değerlendirme | docs/18-test | yapıldı (test bir kez kullanıldı), PR metni yazıldı |
| 19 | docs | Colab defteri | docs/19-colab | dal hazır, PR metni yazıldı |
| 20 | docs | README güncellemesi, zincir süresinin yeniden ölçümü, hafta 4 raporu | docs/20-son-belgeler | dal hazır, PR metni yazıldı |

NLI-TR ön eğitimi onay gerektirdiği için listeye alınmadı.
