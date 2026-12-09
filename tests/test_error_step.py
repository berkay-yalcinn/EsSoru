from essoru.pipeline.error_step import kategoriler


def test_kategoriler():
    k = kategoriler("Burs ne zaman yatar?", "Burs ne zaman yatmaz?")
    assert "olumsuzluk uyuşmuyor" in k and "örtüşme ≥ 0,35" in k and "aynı soru türü" in k
    k = kategoriler("burs", "Yurt ücreti ne kadar?")
    assert "bir taraf en çok 1 içerik kelimesi" in k and "ortak içerik kelimesi yok" in k
