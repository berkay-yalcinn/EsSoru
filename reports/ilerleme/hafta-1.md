# Hafta 1: iskelet, veri, tokenizer (2026-12-09)

## Yapılanlar
- İskelet, Türkçe küçük harf ve normalleştirme, yasak import denetimi (`tools/check_forbidden_imports.py`) ve CI (#1).
- Ham veri sabit sürüm ve SHA-256 ile indiriliyor; TurkQP temizliği, grup bazlı 80/10/10 ayırma, sızıntı tablosu (#2).
- BPE tokenizer (`</w>` işaretli, yığın tabanlı birleştirme), üç korpus × üç sözlük boyutu, morfem sınırı ölçümü (#3).

## Ölçülen sonuçlar
- TurkQP: 3.564 ham çift → 3.437 temiz (18 kendisiyle, 2 çelişkili, 107 tekrar atıldı).
- Ayırma: train 2.751 / val 343 / test 343 çift; bölümler arası ortak soru ve ortak çift 0.
- Tokenizer: soru korpusu / 4000 seçildi; val TF-IDF BPE AUC 0,944 [0,917–0,969], morfem sınırı F1 0,391.

## Sorunlar ve kararlar
- monatis/tqp HuggingFace'te erişilemez oldu (401); aynı veri GitHub deposundan sabit commit ile alındı.
- Leipzig'in geniş alfabesi BPE birleştirmelerini tüketiyordu; büyük korpuslarda nadir karakter eşiği (50) eklendi.
- Val ve testte yalnızca 8'er grup var (çiftlerle bağlı sorular tek grup); val ölçüleri bu yüzden oynak.

## Sonraki adım
Embedding ızgarası ve soru vektörü seçenekleri.
