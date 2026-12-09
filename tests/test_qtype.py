import pytest

from essoru.qtype import question_type, question_types, swap_type


@pytest.mark.parametrize("soru,tur", [
    ("Burs ne zaman verilecek?", "zaman"),
    ("Kütüphane kaçta kapanır?", "zaman"),
    ("Yurt nerede?", "yer"),
    ("Başvuruyu nereye yapmalıyım?", "yer"),
    ("Burs başvurularını kim değerlendiriyor?", "kim"),
    ("Burslar kimlere verilir?", "kim"),
    ("Neden bursum kesildi?", "neden"),
    ("Kayıt nasıl yapılır?", "nasil"),
    ("Okul ücreti ne kadar?", "miktar"),
    ("Kaç kredi almalıyım?", "miktar"),
    ("Hangi burslardan yararlanabilirim?", "hangi"),
    ("Erasmus nedir?", "ne"),
    ("Yurtta internet var mı?", "mi"),
    ("Kulübe kayıt yaptırabilirmiyim", "mi"),
    ("Bilgi almak istiyorum", "diger"),
])
def test_tur(soru, tur):
    assert question_type(soru) == tur


def test_coklu_tur():
    assert question_types("Sınav programını ne zaman ve nereden görebilirim?") == {"zaman", "yer"}


def test_kalip_degistir():
    assert swap_type("Burs ne zaman verilecek?", "yer") == "burs nerede verilecek"
    assert swap_type("Yurt nerede?", "zaman") == "yurt ne zaman"
    assert swap_type("Yurtta internet var mı?", "yer") is None
