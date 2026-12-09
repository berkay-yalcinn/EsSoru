# Tokenizer (BPE)

Kelime sonu işaretli BPE (`src/essoru/bpe.py`), sıfırdan yazıldı. Bütün sayılar `run_all.py` tarafından ölçülür.

Seçim kuralı (önceden yazıldı): val'de TF-IDF BPE kosinüsünün ROC-AUC'si en yüksek olan; 0,005 içinde kalanlarda morfem sınırı F1'i yüksek olan.

## Karşılaştırma

| Korpus | Sözlük | Eğitim (sn) | Sınır P | Sınır R | Sınır F1 | Tam doğru | Parça/kelime (val) | <unk> oranı | Val AUC TF-IDF BPE [%95] | Kontrollü AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| soru | 1.000 | 1,4 | 0,358 | 0,540 | 0,430 | 0,109 | 2,52 | 0,0000 | 0,919 [0,890–0,945] | 0,809 |
| soru **(seçildi)** | 4.000 | 1,5 | 0,451 | 0,345 | 0,391 | 0,136 | 1,63 | 0,0000 | 0,944 [0,917–0,969] | 0,842 |
| soru | 8.000 | 1,6 | 0,406 | 0,230 | 0,294 | 0,102 | 1,42 | 0,0000 | 0,932 [0,904–0,958] | 0,821 |
| soru+leipzig | 1.000 | 30,4 | 0,382 | 0,584 | 0,462 | 0,156 | 2,61 | 0,0000 | 0,935 [0,907–0,958] | 0,840 |
| soru+leipzig | 4.000 | 34,5 | 0,471 | 0,438 | 0,454 | 0,218 | 1,72 | 0,0000 | 0,937 [0,911–0,960] | 0,848 |
| soru+leipzig | 8.000 | 38,4 | 0,537 | 0,354 | 0,427 | 0,190 | 1,45 | 0,0000 | 0,933 [0,905–0,959] | 0,817 |
| soru+tapaco | 1.000 | 6,9 | 0,345 | 0,571 | 0,430 | 0,116 | 2,83 | 0,0000 | 0,919 [0,890–0,947] | 0,806 |
| soru+tapaco | 4.000 | 7,5 | 0,411 | 0,358 | 0,383 | 0,129 | 1,90 | 0,0000 | 0,942 [0,917–0,964] | 0,851 |
| soru+tapaco | 8.000 | 7,8 | 0,455 | 0,270 | 0,339 | 0,143 | 1,60 | 0,0000 | 0,945 [0,920–0,968] | 0,855 |

Sınır P/R/F1: `diagnostics/morfem.tsv` (150 kelime, elle bölünmüş) üzerinde mikro ortalama. Tam doğru: bütün sınırları birebir tutan kelime oranı.

## Morfem türüne göre sınır F1

| Korpus | Sözlük | fiil_cekim | isim_cekim | ses_degisimi | yapim |
|---|---|---|---|---|---|
| soru | 1.000 | 0,423 | 0,432 | 0,190 | 0,579 |
| soru | 4.000 | 0,336 | 0,397 | 0,000 | 0,769 |
| soru | 8.000 | 0,259 | 0,280 | 0,000 | 0,696 |
| soru+leipzig | 1.000 | 0,551 | 0,416 | 0,182 | 0,649 |
| soru+leipzig | 4.000 | 0,493 | 0,431 | 0,125 | 0,692 |
| soru+leipzig | 8.000 | 0,431 | 0,420 | 0,125 | 0,667 |
| soru+tapaco | 1.000 | 0,397 | 0,435 | 0,200 | 0,632 |
| soru+tapaco | 4.000 | 0,254 | 0,411 | 0,143 | 0,786 |
| soru+tapaco | 8.000 | 0,202 | 0,396 | 0,000 | 0,636 |

## Örnek bölmeler (seçilen tokenizer ile karşılaştırma)

| Kelime | soru 1000 | soru 4000 | soru 8000 |
|---|---|---|---|
| kitaplarımdan | kita p ları m dan· | kitap ları m dan· | kitap ları mdan· |
| başvurabilirim | başvu ra bilirim· | başvu ra bilirim· | başvurabilirim· |
| üniversitemizde | ünivers i te m iz de· | üniversi tem izde· | üniversi tem izde· |
| burslarım | bur s ları m· | burs larım· | burs larım· |
| artırılacak | ar tır ı la cak· | ar tır ı la cak· | artır ı la cak· |
| yemekhanede | yeme k han ede· | yeme k han ede· | yeme k han ede· |

`·` kelime sonu işaretidir (`</w>`).

## Yorum

- Seçilen: **soru / 4000**, val AUC 0,944 [0,917–0,969].
- Yapılandırmalar arasında en büyük val AUC farkı 0,026; seçilen modelin bootstrap aralığının yarı genişliği 0,026. İkisi yaklaşık eşit; seçim istatistik olarak belirleyici değil.
- Sözlük büyüdükçe morfem sınırı duyarlılığı düşüyor (0,540 → 0,345 → 0,230): sık ekli kelimeler tek parçaya birleşiyor, ek sınırları kayboluyor.
- Morfem sınırı F1'i en yüksek yapılandırma: soru+leipzig / 1000 (0,462). BPE sıklığa göre birleştirir, ek sınırını bilmez.
