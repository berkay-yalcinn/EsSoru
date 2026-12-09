from essoru.text import turkish_lower, normalize, words


def test_turkce_kucuk_harf():
    assert turkish_lower("IRMAK İzmir") == "ırmak izmir"
    assert turkish_lower("ŞÇÖĞÜ") == "şçöğü"


def test_normalize_noktalama_ve_bosluk():
    assert normalize("  Burs   için nereye başvurmalıyım ?? ") == "burs için nereye başvurmalıyım"
    assert normalize("Ankara'da, okul...ne zaman?") == "ankarada okul ne zaman"
    assert normalize("İ̇stanbul") == "istanbul"


def test_normalize_sayilar_korunur():
    assert normalize("2. sınıf 3,5 kredi") == "2. sınıf 3,5 kredi"


def test_sapka_kaldirilir():
    assert normalize("Kâğıt hâlâ") == "kağıt hala"


def test_words():
    assert words("Burs ne zaman verilecek?") == ["burs", "ne", "zaman", "verilecek"]
    assert words("") == []
