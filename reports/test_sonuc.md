# Test kümesinde tek seferlik son değerlendirme

Bu rapor `scripts/final_test.py` tarafından bir kez üretildi. Test: 343 çift (143 'aynı'). Eşikler val'de seçildi, testte hiçbir ayar yapılmadı.

| Yöntem | Eşik (val) | Doğruluk [%95 Wilson] | P | R | F1 | ROC-AUC [%95 bootstrap] | Kontrollü AUC |
|---|---|---|---|---|---|---|---|
| hepsine 'aynı' | 1,000 | 0,583 [0,530–0,634] | 0,000 | 0,000 | 0,000 | 0,500 [0,500–0,500] | 0,500 |
| TF-IDF kelime | 0,187 | 0,764 [0,716–0,806] | 0,670 | 0,853 | 0,751 | 0,849 [0,806–0,890] | 0,650 |
| TF-IDF BPE | 0,232 | 0,770 [0,722–0,811] | 0,662 | 0,916 | 0,768 | 0,851 [0,811–0,887] | 0,713 |
| embedding kosinüs (tfidf_pc) | 0,329 | 0,790 [0,744–0,830] | 0,692 | 0,895 | 0,780 | 0,903 [0,872–0,932] | 0,820 |
| **seçilen: MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz + kök bulucu, sayı ve ikame** | 0,240 | 0,787 [0,741–0,827] | 0,677 | 0,937 | 0,786 | 0,883 [0,845–0,917] | 0,799 |

## Zor çiftler ve denetimler

| Yöntem | Zor 'farklı' ret | Zor 'aynı' kabul | İlgisiz ret | Değişmezlik | Tutarlılık aşımı | Ham tutarlılık aşımı |
|---|---|---|---|---|---|---|
| hepsine 'aynı' | 1,000 (n=24) | 0,000 (n=44) | 1,000 (n=300) | 1,000 | 0,000 | 0,000 |
| TF-IDF kelime | 0,000 (n=24) | 0,545 (n=44) | 0,997 (n=300) | 0,984 | 0,000 | 0,000 |
| TF-IDF BPE | 0,042 (n=24) | 0,773 (n=44) | 1,000 (n=300) | 0,973 | 0,000 | 0,000 |
| embedding kosinüs (tfidf_pc) | 0,167 (n=24) | 0,750 (n=44) | 0,903 (n=300) | 0,937 | 0,000 | 0,000 |
| **seçilen: MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz + kök bulucu, sayı ve ikame** | 0,125 (n=24) | 0,886 (n=44) | 0,960 (n=300) | 1,000 | 0,000 | 0,126 |

## Önceki projenin test sonuçları

Görev metnindeki önceki sonuçlar başka bir ayrım ve veri temizliğiyle ölçüldü; doğrudan kıyas değil, yalnızca bağlam içindir.

| Yöntem | Doğruluk | ROC-AUC | Zor 'farklı' ret |
|---|---|---|---|
| önceki seçilen model | 0,724 | 0,825 | 0,448 |
| önceki TF-IDF BPE | 0,733 | 0,812 | – |
| önceki embedding kosinüs | 0,773 | 0,854 | – |

## Yorum (rapor üretildikten sonra elle eklendi; tablolar değiştirilmedi)

- Val'den teste belirgin düşüş var. Seçilen sistemde doğruluk 0,898 → 0,787, AUC 0,948 → 0,883. TF-IDF BPE'de 0,904 → 0,770 ve 0,944 → 0,851. Embedding kosinüste 0,848 → 0,790 ve 0,914 → 0,903.
- Testte en yüksek AUC'yi embedding kosinüs aldı (0,903); seçilen sistem 0,883. Aralıklar örtüşüyor ([0,872–0,932] ve [0,845–0,917]). Val'e göre yapılan seçim, testte en iyi yöntemi bulamadı.
- Olası neden: val ve test 8'er gruptan oluşuyor. Seçim ve ek alma kararları birkaç konuya göre verildi (hata analizinde hataların iki gruba yığıldığı görülmüştü). Tohumlar arası AUC sapması (0,008) da ek alma eşiğinden büyüktü.
- Eşik (0,240) val'de seçildi. Testte kesinlik 0,677, duyarlılık 0,937: model 'aynı' demeye yatkın. Bu eğilim val hata analizinde ve demodaki aramada da görülmüştü.
- Zor 'farklı' ret 0,125 (n=24), önceki projenin 0,448'inden düşük. Ayrım ve temizlik farklı olduğu için doğrudan kıyas değil.
- Kabul sınırları val için tanımlanmıştı; test doğruluğu yine de 0,78'in üstünde (0,787, aralığın alt ucu 0,741).

## Test kullanıldıktan sonra yapılan değişiklikler

Yok. Test sonucuna göre hiçbir model, eşik, özellik ya da seçim değiştirilmedi. Bundan sonra yapılacak her değişiklik burada ve `docs/secim_kurali.md` içinde belgelenmelidir; test kümesi yeniden kullanılmamalıdır.
