from essoru.augment import negate_question, negation_negatives
from essoru.features import has_negation


def test_olumsuzlama_kurallari():
    assert negate_question("Burs başvurusu ne zaman yapılır?") == "Burs başvurusu ne zaman yapılmaz?"
    assert negate_question("Kütüphane hafta sonu açılıyor mu?") == "Kütüphane hafta sonu açılmıyor mu?"
    assert negate_question("Yurtta yemek veriliyor mu?") == "Yurtta yemek verilmiyor mu?"
    assert negate_question("Bu ders kredili sayılır mı?") == "Bu ders kredili sayılmaz mı?"
    assert negate_question("Okulda yurt var mı?") == "Okulda yurt yok mu?"
    assert negate_question("Ücret iade edilir mi?") == "Ücret iade edilmez mi?"


def test_olumsuzlanamayan_soru_none_doner():
    assert negate_question("Burs ne kadar?") is None
    assert negate_question("Yemek verilmiyor mu?") is None


def test_olumsuz_negatifler():
    sorular = ["Burs başvurusu ne zaman yapılır?", "Burs ne kadar?", "Yurtta yemek veriliyor mu?",
               "Kayıt nasıl yapılır?"]
    out = negation_negatives(sorular, 10, seed=1)
    assert len(out) == 3
    for a, b, y in out:
        assert y == 0 and not has_negation(a) and has_negation(b)
    assert negation_negatives(sorular, 2, seed=1) == negation_negatives(sorular, 2, seed=1)
