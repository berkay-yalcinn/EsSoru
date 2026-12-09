from essoru.stemmer import stem


def test_isim_cekimleri():
    assert stem("kitaplarımdan") == "kitap"
    assert stem("burslarımız") == "burs"
    assert stem("derslerimizden") == "ders"
    assert stem("üniversitesinde") == "üniversite"
    assert stem("bursun") == "burs"


def test_unsuz_yumusamasi_geri_alinir():
    assert stem("kitabı") == "kitap"
    assert stem("rengi") == "renk"


def test_fiil_ve_kisa_kelimeler():
    assert stem("başvurdum") == "başvur"
    assert stem("burs") == "burs"
    assert stem("ne") == "ne"
    assert stem("Kitaplar") == "kitap"


def test_kok_en_az_uc_harf_ve_unlu():
    for k in ["dersler", "alındı", "sınavlar", "yurtta"]:
        s = stem(k)
        assert len(s) >= 3 and any(h in "aeıioöuü" for h in s)
