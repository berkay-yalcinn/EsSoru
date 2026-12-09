from essoru.stemmer import stem, strip_chain

SOZLUK = {"üniversite", "üniversitede", "başvur", "başvuru", "burs", "ders", "kitap"}


def test_isim_cekimleri():
    assert stem("kitaplarımdan") == "kitap"
    assert stem("burslarımız") == "burs"
    assert stem("derslerimizden") == "ders"
    assert stem("üniversitesinde", SOZLUK) == "üniversite"
    assert stem("bursun", SOZLUK) == "burs"


def test_unsuz_yumusamasi_geri_alinir():
    assert stem("kitabı") == "kitap"
    assert stem("rengi") == "renk"


def test_fiil_ve_kisa_kelimeler():
    assert stem("başvurdum", SOZLUK) == "başvur"
    assert stem("üniversite", SOZLUK) == "üniversite"
    assert stem("burs") == "burs"
    assert stem("ne") == "ne"
    assert stem("Kitaplar") == "kitap"


def test_kok_en_az_uc_harf_ve_unlu():
    for k in ["dersler", "alındı", "sınavlar", "yurtta"]:
        s = stem(k)
        assert len(s) >= 3 and any(h in "aeıioöuü" for h in s)


def test_zincir_ilk_eleman_kelimenin_kendisi():
    z = strip_chain("Kitaplarımdan")
    assert z[0] == "kitaplarımdan" and z[-1] == "kitap"
