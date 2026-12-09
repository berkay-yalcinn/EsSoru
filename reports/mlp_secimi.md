# Sınıflandırıcı ve MLP seçimi

Bütün adaylar train'in %85'lik 'fit' gruplarıyla eğitilir; erken durma ve Platt kalibrasyonu train'in %15'lik 'erken durma' gruplarındaki gerçek çiftlerle yapılır (yapay örnek eklenmez). Eşik val'de doğruluğu en yükselten değerdir. Seçim kuralı `docs/secim_kurali.md` içinde önceden yazıldı.

Kabul sınırları: val doğruluğu ≥ 0,78; ilgisiz ret ≥ 0,90; ek farkı her türde ≥ 0,85; değişmezlik ≥ 0,95; tutarlılık aşımı ≤ 0,10.

Puan tavanı: her adayda bir çiftin puanı, iki sorunun kendisiyle aldığı ham puanların küçüğüyle sınırlanır (puan(a,b) ≤ min(m(a,a), m(b,b))). 'Tutarlılık aşımı' tavanlı puanla, 'ham tutarlılık aşımı' tavansız model puanıyla ölçülür; tavan bu nedenle ilk sütunu yapı gereği 0 yapar, modelin kendi tutarsızlığı ikinci sütunda görülür (bkz. `docs/secim_kurali.md`, değişiklik 4).

Aday uzayı: 4 artırma (yok / soru=kendisi + tür değiştirme / + ilgisiz negatif / + olumsuzlama) × 2 özellik kümesi (temel 17 özellik / + soru vektörü |u−v| ve u⊙v) × 9 model (LR, 4 MLP, 4 VE birleşimi) = 72 aday. MLP: tek gizli katman, tanh, Adam (lr 0,005), en çok 300 dönem, sabır 20.

**Seçilen:** MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz

## Bütün adaylar (zor 'farklı' reddine göre sıralı)

| Aday | Sınır | Val doğruluk | Val AUC | Zor farklı ret | Zor aynı kabul | İlgisiz ret | Ek farkı en düşük | Değişmezlik | Tutarlılık aşımı | Ham tutarlılık aşımı |
|---|---|---|---|---|---|---|---|---|---|---|
| **MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz** | 5/5 | 0,886 | 0,936 | 0,000 | 0,761 | 0,977 | 0,900 | 1,000 | 0,000 | 0,203 |
| MLP h16 l2=0.01 | temel | artırma: oz+tur+ilgisiz+olumsuz | 5/5 | 0,883 | 0,935 | 0,000 | 0,761 | 0,977 | 1,000 | 1,000 | 0,000 | 0,203 |
| VE(LR, MLP h64 l2=0.01) | temel+vektor | artırma: oz+tur+ilgisiz | 4/5 | 0,808 | 0,864 | 0,429 | 0,413 | 0,940 | 0,000 | 1,000 | 0,000 | 0,056 |
| VE(LR, MLP h64 l2=0.01) | temel+vektor | artırma: yok | 4/5 | 0,843 | 0,908 | 0,286 | 0,457 | 0,947 | 0,000 | 1,000 | 0,000 | 0,014 |
| LR | temel+vektor | artırma: yok | 4/5 | 0,851 | 0,908 | 0,286 | 0,478 | 0,953 | 0,000 | 1,000 | 0,000 | 0,000 |
| VE(LR, MLP h64 l2=0.001) | temel+vektor | artırma: yok | 4/5 | 0,851 | 0,901 | 0,286 | 0,522 | 0,933 | 0,000 | 1,000 | 0,000 | 0,014 |
| MLP h16 l2=0.01 | temel+vektor | artırma: yok | 4/5 | 0,834 | 0,901 | 0,286 | 0,478 | 0,953 | 0,000 | 1,000 | 0,000 | 0,014 |
| MLP h64 l2=0.001 | temel+vektor | artırma: yok | 4/5 | 0,848 | 0,889 | 0,286 | 0,457 | 0,963 | 0,000 | 1,000 | 0,000 | 0,014 |
| MLP h64 l2=0.01 | temel+vektor | artırma: yok | 4/5 | 0,825 | 0,887 | 0,286 | 0,478 | 0,933 | 0,000 | 1,000 | 0,000 | 0,049 |
| MLP h64 l2=0.01 | temel+vektor | artırma: oz+tur+ilgisiz | 4/5 | 0,822 | 0,880 | 0,286 | 0,478 | 0,937 | 0,000 | 1,000 | 0,000 | 0,105 |
| MLP h64 l2=0.001 | temel | artırma: oz+tur+ilgisiz+olumsuz | 4/5 | 0,895 | 0,944 | 0,143 | 0,761 | 0,987 | 0,600 | 1,000 | 0,000 | 0,098 |
| VE(LR, MLP h64 l2=0.001) | temel | artırma: yok | 4/5 | 0,892 | 0,942 | 0,143 | 0,891 | 0,987 | 0,000 | 1,000 | 0,000 | 0,490 |
| VE(LR, MLP h16 l2=0.001) | temel | artırma: yok | 4/5 | 0,892 | 0,942 | 0,143 | 0,913 | 0,987 | 0,000 | 1,000 | 0,000 | 0,552 |
| MLP h16 l2=0.001 | temel | artırma: oz+tur+ilgisiz+olumsuz | 4/5 | 0,880 | 0,939 | 0,143 | 0,674 | 1,000 | 0,500 | 1,000 | 0,000 | 0,147 |
| MLP h64 l2=0.01 | temel | artırma: yok | 4/5 | 0,895 | 0,937 | 0,143 | 0,761 | 0,990 | 0,000 | 1,000 | 0,000 | 0,448 |
| MLP h16 l2=0.001 | temel | artırma: yok | 4/5 | 0,889 | 0,937 | 0,143 | 0,826 | 0,990 | 0,000 | 1,000 | 0,000 | 0,622 |
| MLP h64 l2=0.001 | temel | artırma: oz+tur+ilgisiz | 4/5 | 0,878 | 0,936 | 0,143 | 0,761 | 0,990 | 0,000 | 1,000 | 0,000 | 0,196 |
| MLP h64 l2=0.001 | temel | artırma: yok | 4/5 | 0,892 | 0,935 | 0,143 | 0,826 | 0,987 | 0,000 | 1,000 | 0,000 | 0,531 |
| VE(LR, MLP h64 l2=0.01) | temel | artırma: yok | 4/5 | 0,883 | 0,935 | 0,143 | 0,761 | 0,987 | 0,000 | 1,000 | 0,000 | 0,434 |
| MLP h16 l2=0.001 | temel | artırma: oz+tur | 4/5 | 0,886 | 0,932 | 0,143 | 0,826 | 0,983 | 0,000 | 1,000 | 0,000 | 0,147 |
| MLP h64 l2=0.001 | temel | artırma: oz+tur | 4/5 | 0,886 | 0,930 | 0,143 | 0,804 | 0,980 | 0,000 | 1,000 | 0,000 | 0,147 |
| MLP h16 l2=0.001 | temel | artırma: oz+tur+ilgisiz | 4/5 | 0,869 | 0,930 | 0,143 | 0,783 | 0,987 | 0,000 | 1,000 | 0,000 | 0,161 |
| VE(LR, MLP h64 l2=0.001) | temel | artırma: oz+tur | 4/5 | 0,872 | 0,927 | 0,143 | 0,783 | 0,960 | 0,000 | 1,000 | 0,000 | 0,371 |
| MLP h16 l2=0.01 | temel | artırma: yok | 4/5 | 0,886 | 0,926 | 0,143 | 0,761 | 0,990 | 0,000 | 1,000 | 0,000 | 0,524 |
| VE(LR, MLP h16 l2=0.01) | temel | artırma: yok | 4/5 | 0,875 | 0,925 | 0,143 | 0,761 | 0,987 | 0,000 | 1,000 | 0,000 | 0,503 |
| VE(LR, MLP h16 l2=0.001) | temel | artırma: oz+tur+ilgisiz+olumsuz | 4/5 | 0,875 | 0,915 | 0,143 | 0,761 | 0,983 | 0,600 | 1,000 | 0,000 | 0,336 |
| LR | temel | artırma: yok | 4/5 | 0,840 | 0,914 | 0,143 | 0,674 | 0,993 | 0,000 | 1,000 | 0,000 | 0,385 |
| VE(LR, MLP h16 l2=0.001) | temel+vektor | artırma: yok | 4/5 | 0,860 | 0,913 | 0,143 | 0,543 | 0,943 | 0,000 | 1,000 | 0,000 | 0,000 |
| MLP h16 l2=0.001 | temel+vektor | artırma: yok | 4/5 | 0,857 | 0,911 | 0,143 | 0,500 | 0,977 | 0,000 | 1,000 | 0,000 | 0,000 |
| VE(LR, MLP h16 l2=0.01) | temel+vektor | artırma: yok | 4/5 | 0,848 | 0,910 | 0,143 | 0,457 | 0,950 | 0,000 | 1,000 | 0,000 | 0,007 |
| LR | temel | artırma: oz+tur | 4/5 | 0,834 | 0,896 | 0,143 | 0,587 | 0,970 | 0,000 | 1,000 | 0,000 | 0,392 |
| MLP h64 l2=0.01 | temel | artırma: oz+tur | 4/5 | 0,889 | 0,943 | 0,000 | 0,739 | 0,980 | 0,000 | 1,000 | 0,000 | 0,091 |
| MLP h16 l2=0.01 | temel | artırma: oz+tur | 4/5 | 0,878 | 0,931 | 0,000 | 0,761 | 0,980 | 0,000 | 1,000 | 0,000 | 0,119 |
| VE(LR, MLP h64 l2=0.01) | temel | artırma: oz+tur | 4/5 | 0,880 | 0,930 | 0,000 | 0,761 | 0,977 | 0,000 | 1,000 | 0,000 | 0,371 |
| MLP h64 l2=0.01 | temel | artırma: oz+tur+ilgisiz | 4/5 | 0,854 | 0,926 | 0,000 | 0,761 | 0,983 | 0,000 | 1,000 | 0,000 | 0,175 |
| VE(LR, MLP h64 l2=0.001) | temel | artırma: oz+tur+ilgisiz+olumsuz | 4/5 | 0,886 | 0,925 | 0,000 | 0,804 | 0,983 | 0,600 | 1,000 | 0,000 | 0,350 |
| VE(LR, MLP h16 l2=0.001) | temel | artırma: oz+tur | 4/5 | 0,872 | 0,923 | 0,000 | 0,804 | 0,980 | 0,000 | 1,000 | 0,000 | 0,357 |
| VE(LR, MLP h64 l2=0.001) | temel | artırma: oz+tur+ilgisiz | 4/5 | 0,880 | 0,922 | 0,000 | 0,870 | 0,977 | 0,000 | 1,000 | 0,000 | 0,427 |
| MLP h16 l2=0.01 | temel | artırma: oz+tur+ilgisiz | 4/5 | 0,854 | 0,922 | 0,000 | 0,783 | 0,980 | 0,000 | 1,000 | 0,000 | 0,189 |
| VE(LR, MLP h16 l2=0.01) | temel | artırma: oz+tur | 4/5 | 0,860 | 0,918 | 0,000 | 0,717 | 0,980 | 0,000 | 1,000 | 0,000 | 0,371 |
| VE(LR, MLP h64 l2=0.01) | temel | artırma: oz+tur+ilgisiz+olumsuz | 4/5 | 0,883 | 0,916 | 0,000 | 0,761 | 0,977 | 0,800 | 1,000 | 0,000 | 0,322 |
| VE(LR, MLP h16 l2=0.001) | temel | artırma: oz+tur+ilgisiz | 4/5 | 0,860 | 0,916 | 0,000 | 0,826 | 0,977 | 0,000 | 1,000 | 0,000 | 0,427 |
| VE(LR, MLP h64 l2=0.01) | temel | artırma: oz+tur+ilgisiz | 4/5 | 0,851 | 0,915 | 0,000 | 0,783 | 0,980 | 0,000 | 1,000 | 0,000 | 0,420 |
| VE(LR, MLP h16 l2=0.01) | temel | artırma: oz+tur+ilgisiz+olumsuz | 4/5 | 0,878 | 0,914 | 0,000 | 0,761 | 0,977 | 0,700 | 1,000 | 0,000 | 0,336 |
| VE(LR, MLP h16 l2=0.01) | temel | artırma: oz+tur+ilgisiz | 4/5 | 0,845 | 0,911 | 0,000 | 0,761 | 0,980 | 0,000 | 1,000 | 0,000 | 0,413 |
| LR | temel | artırma: oz+tur+ilgisiz | 4/5 | 0,851 | 0,902 | 0,000 | 0,739 | 0,957 | 0,000 | 1,000 | 0,000 | 0,441 |
| LR | temel | artırma: oz+tur+ilgisiz+olumsuz | 4/5 | 0,857 | 0,897 | 0,000 | 0,739 | 0,957 | 0,600 | 1,000 | 0,000 | 0,357 |
| MLP h16 l2=0.01 | temel+vektor | artırma: oz+tur | 3/5 | 0,816 | 0,864 | 0,429 | 0,522 | 0,833 | 0,000 | 1,000 | 0,000 | 0,105 |
| MLP h16 l2=0.01 | temel+vektor | artırma: oz+tur+ilgisiz | 3/5 | 0,828 | 0,863 | 0,429 | 0,565 | 0,853 | 0,000 | 1,000 | 0,000 | 0,161 |
| VE(LR, MLP h16 l2=0.01) | temel+vektor | artırma: oz+tur+ilgisiz | 3/5 | 0,813 | 0,850 | 0,429 | 0,543 | 0,767 | 0,000 | 1,000 | 0,000 | 0,070 |
| VE(LR, MLP h16 l2=0.01) | temel+vektor | artırma: oz+tur | 3/5 | 0,805 | 0,844 | 0,429 | 0,609 | 0,663 | 0,000 | 1,000 | 0,000 | 0,056 |
| VE(LR, MLP h64 l2=0.01) | temel+vektor | artırma: oz+tur | 3/5 | 0,790 | 0,833 | 0,429 | 0,522 | 0,787 | 0,000 | 1,000 | 0,000 | 0,063 |
| MLP h16 l2=0.01 | temel+vektor | artırma: oz+tur+ilgisiz+olumsuz | 3/5 | 0,790 | 0,828 | 0,429 | 0,457 | 0,870 | 0,700 | 1,000 | 0,000 | 0,161 |
| VE(LR, MLP h16 l2=0.01) | temel+vektor | artırma: oz+tur+ilgisiz+olumsuz | 3/5 | 0,787 | 0,821 | 0,429 | 0,609 | 0,773 | 0,700 | 1,000 | 0,000 | 0,126 |
| MLP h16 l2=0.001 | temel+vektor | artırma: oz+tur+ilgisiz+olumsuz | 3/5 | 0,767 | 0,804 | 0,429 | 0,478 | 0,900 | 0,700 | 1,000 | 0,000 | 0,210 |
| MLP h64 l2=0.001 | temel+vektor | artırma: oz+tur+ilgisiz+olumsuz | 3/5 | 0,743 | 0,765 | 0,429 | 0,435 | 0,917 | 0,600 | 1,000 | 0,000 | 0,210 |
| MLP h64 l2=0.01 | temel+vektor | artırma: oz+tur+ilgisiz+olumsuz | 3/5 | 0,860 | 0,913 | 0,286 | 0,717 | 0,867 | 0,600 | 1,000 | 0,000 | 0,196 |
| MLP h64 l2=0.01 | temel+vektor | artırma: oz+tur | 3/5 | 0,805 | 0,858 | 0,286 | 0,630 | 0,757 | 0,000 | 1,000 | 0,000 | 0,210 |
| VE(LR, MLP h64 l2=0.01) | temel+vektor | artırma: oz+tur+ilgisiz+olumsuz | 3/5 | 0,828 | 0,883 | 0,143 | 0,739 | 0,820 | 0,500 | 1,000 | 0,000 | 0,112 |
| VE(LR, MLP h16 l2=0.001) | temel+vektor | artırma: oz+tur+ilgisiz | 2/5 | 0,773 | 0,828 | 0,429 | 0,435 | 0,743 | 0,000 | 1,000 | 0,000 | 0,168 |
| LR | temel+vektor | artırma: oz+tur+ilgisiz | 2/5 | 0,764 | 0,821 | 0,429 | 0,413 | 0,757 | 0,000 | 1,000 | 0,000 | 0,070 |
| VE(LR, MLP h64 l2=0.001) | temel+vektor | artırma: oz+tur+ilgisiz | 2/5 | 0,764 | 0,814 | 0,429 | 0,457 | 0,790 | 0,000 | 1,000 | 0,000 | 0,084 |
| LR | temel+vektor | artırma: oz+tur | 2/5 | 0,764 | 0,811 | 0,429 | 0,500 | 0,610 | 0,000 | 1,000 | 0,000 | 0,056 |
| MLP h64 l2=0.001 | temel+vektor | artırma: oz+tur+ilgisiz | 2/5 | 0,767 | 0,810 | 0,429 | 0,522 | 0,790 | 0,000 | 1,000 | 0,000 | 0,168 |
| VE(LR, MLP h16 l2=0.001) | temel+vektor | artırma: oz+tur+ilgisiz+olumsuz | 2/5 | 0,764 | 0,805 | 0,429 | 0,457 | 0,893 | 0,700 | 1,000 | 0,000 | 0,182 |
| LR | temel+vektor | artırma: oz+tur+ilgisiz+olumsuz | 2/5 | 0,767 | 0,804 | 0,429 | 0,435 | 0,867 | 0,700 | 1,000 | 0,000 | 0,112 |
| VE(LR, MLP h64 l2=0.001) | temel+vektor | artırma: oz+tur | 2/5 | 0,749 | 0,792 | 0,429 | 0,609 | 0,440 | 0,000 | 1,000 | 0,000 | 0,224 |
| MLP h16 l2=0.001 | temel+vektor | artırma: oz+tur | 2/5 | 0,746 | 0,786 | 0,429 | 0,478 | 0,723 | 0,000 | 1,000 | 0,000 | 0,182 |
| VE(LR, MLP h64 l2=0.001) | temel+vektor | artırma: oz+tur+ilgisiz+olumsuz | 2/5 | 0,749 | 0,782 | 0,429 | 0,587 | 0,760 | 0,700 | 1,000 | 0,000 | 0,161 |
| MLP h64 l2=0.001 | temel+vektor | artırma: oz+tur | 2/5 | 0,735 | 0,765 | 0,429 | 0,565 | 0,447 | 0,000 | 1,000 | 0,000 | 0,238 |
| MLP h16 l2=0.001 | temel+vektor | artırma: oz+tur+ilgisiz | 2/5 | 0,776 | 0,824 | 0,286 | 0,565 | 0,563 | 0,000 | 1,000 | 0,000 | 0,217 |
| VE(LR, MLP h16 l2=0.001) | temel+vektor | artırma: oz+tur | 2/5 | 0,743 | 0,803 | 0,286 | 0,478 | 0,623 | 0,000 | 1,000 | 0,000 | 0,133 |

Bütün sınırları geçen aday sayısı: 2 / 72.

- val doğruluğu sınırını geçen: 57
- ilgisiz ret sınırını geçen: 49
- ek farkı sınırını geçen: 2
- değişmezlik sınırını geçen: 72
- tutarlılık sınırını geçen: 72
