# Veri istatistikleri

Bu rapor `scripts/prepare_data.py` tarafından üretilir; bütün sayılar ölçülmüştür.

## Kaynaklar

| Kaynak | Dosya | SHA-256 (ilk 12) | Lisans |
|---|---|---|---|
| turkqp | TurkQP.csv | bbf58dca9ba1 | depoda lisans belirtilmemiş; yalnızca araştırma amaçlı yerel kullanım |
| tqp_train | tqp_train.csv | c8b160fab3ed | TaPaCo türevi (CC BY 2.0) |
| tqp_dev | tqp_dev.csv | 70f4137b7fc2 | TaPaCo türevi (CC BY 2.0) |
| leipzig_web | tur-tr_web_2019_100K.tar.gz | 0a227400af42 | CC BY 4.0 |
| leipzig_news | tur_news_2024_100K.tar.gz | 3e1c7ce5868f | CC BY 4.0 |
| leipzig_wiki | tur_wikipedia_2021_100K.tar.gz | 732122ae3d9b | CC BY 4.0 |
| tapaco | tapaco_v1.0.zip | b8463e8087df | CC BY 2.0 |
| kenet | kenet.xml | 4023b4f815dc | GPL-3.0 (yalnızca yerel kullanım, dağıtılmaz) |

## TurkQP temizliği

| Adım | Çift |
|---|---|
| ham | 3.564 |
| kendisiyle eşlenen (atıldı) | 18 |
| çelişkili anahtar sayısı | 1 |
| çelişkili satır (atıldı) | 2 |
| tekrar (atıldı) | 107 |
| temiz | 3.437 |

## Grup bazlı ayırma (seed 42, hedef 80/10/10)

Çiftlerle bağlı sorular (a–b, b–c) tek grup sayılır ve grup bütün olarak bir bölüme gider.

| Bölüm | Çift | Oran | Pozitif | Pozitif oranı | Grup | Soru |
|---|---|---|---|---|---|---|
| train | 2.751 | 0,800 | 1.069 | 0,389 | 48 | 1.058 |
| val | 343 | 0,100 | 143 | 0,417 | 8 | 142 |
| test | 343 | 0,100 | 143 | 0,417 | 8 | 142 |

## Sızıntı denetimi

Yakın kopya: kelime Jaccard benzerliği 0,8 ve üstü olan başka bölümdeki soru.

| Bölümler | Ortak soru | Ortak çift | Yakın kopya soru |
|---|---|---|---|
| train-val | 0 | 0 | 1 |
| train-test | 0 | 0 | 0 |
| val-test | 0 | 0 | 0 |

## Örtüşme dağılımı (ortak kelime sayısı, train)

|  | 0 | 1 | 2 | 3 | 4 | 5+ |
|---|---|---|---|---|---|---|
| etiket 1 | 0,079 | 0,173 | 0,277 | 0,210 | 0,119 | 0,143 |
| etiket 0 | 0,506 | 0,275 | 0,098 | 0,036 | 0,056 | 0,030 |

## TQP

| Adım | Sayı |
|---|---|
| ham çift (train+dev) | 56.208 |
| temiz çift | 28.104 |
| val/test sorusuyla çakışan (atıldı) | 0 |
| kalan çift | 28.104 |
| benzersiz cümle | 19.025 |

TQP etiketli eğitim verisi olarak kullanılmaz; ham metin ve eş anlamlı ifade kaynağıdır.

## Ek ham metin

| Kaynak | Cümle | Val/test süzgecinden sonra | Kelime |
|---|---|---|---|
| Leipzig web | 100.000 | 100.000 | 1.433.745 |
| Leipzig news | 100.000 | 100.000 | 1.390.952 |
| Leipzig wiki | 100.000 | 100.000 | 1.290.980 |
| TaPaCo tr | 142.229 | 142.229 | – |

TaPaCo tr: 56.338 eş anlamlı grup, 19.411 soru cümlesi. TQP, TaPaCo'nun soru işaretiyle biten gruplarından türetilmiştir.

## KeNet

Tek kelimelik 48.715 lemma, 54.180 synset, 943 zıt anlamlı synset çifti. Yalnızca yerelde, eş/zıt anlam özellikleri için kullanılır (GPL-3.0, dağıtılmaz).
