import numpy as np

from essoru.extras import EkOzellik


class Taban:
    names = ["a"]
    vektor = False
    tur_egilim = {}

    def features(self, q1, q2):
        return np.array([float(len(q1))])


def test_ek_ozellik_sutun_ekler():
    f = EkOzellik(Taban(), [("uzunluk_b", lambda a, b: len(b)), ("ayni", lambda a, b: a == b)])
    assert f.names == ["a", "uzunluk_b", "ayni"]
    X = f.matrix([("ab", "abc"), ("x", "x")])
    assert X.shape == (2, 3)
    assert np.allclose(X, [[2, 3, 0], [1, 1, 1]])
    assert f.matrix([]).shape == (0, 3)


def test_kenet_ozellikleri(tmp_path, monkeypatch):
    import essoru.paths as paths
    from essoru.extras import kenet_ozellikleri
    (tmp_path / "kenet_lemma.tsv").write_text("lemma\tsynset\nucuz\tS1\npahalı\tS2\nücret\tS3\nharç\tS3\n",
                                             encoding="utf-8")
    (tmp_path / "kenet_zit.tsv").write_text("synset_a\tsynset_b\nS1\tS2\n", encoding="utf-8")
    monkeypatch.setattr(paths, "PROC", tmp_path)

    class E:
        w2i = {"ucuz": 0, "pahalı": 1, "ücret": 2, "harç": 3, "yurt": 4}

    class K:
        emb = E()

    f = dict(kenet_ozellikleri(K()))
    assert f["zit_anlam"]("Yurt ucuz mu?", "Yurt pahalı mı?") == 1.0
    assert f["zit_anlam"]("Yurt ücret ne?", "Yurt harç ne?") == 0.0
    assert f["es_anlam_kapsama"]("Yurt ücret ne kadar?", "Yurt harç ne kadar?") == 1.0
    assert f["es_anlam_kapsama"]("Yurt ucuz mu?", "Yurt ucuz mu?") == 1.0


def test_kapsam_ozellikleri():
    from essoru.extras import kapsam_ozellikleri

    class E:
        w2i = {"burs": 0, "başvuru": 1, "yurt": 2}

    class K:
        emb = E()

    f = dict(kapsam_ozellikleri(K()))
    assert f["kapsam_kisa"]("burs", "Burs başvurusu nereye yapılır?") == 1.0
    assert f["kapsam_kisa"]("yurt", "Burs başvurusu nereye yapılır?") == 0.0
    assert f["kisa_girdi"]("burs", "Burs başvurusu nereye yapılır?") == 1.0
    assert f["kisa_girdi"]("Burs başvurusu nereye yapılır?", "Yurt başvurusu nereye yapılır?") == 0.0


def test_kisaltma_artirmasi():
    from essoru.augment import truncation_negatives
    sorular = ["Burs başvurusu nereye yapılır?", "Yurt ücreti ne kadar?", "Ne?"]
    out = truncation_negatives(sorular, 10, seed=1)
    assert out and all(y == 0 and len(a.split()) <= 2 and a.lower() in b.lower() for a, b, y in out)
    assert truncation_negatives(sorular, 10, seed=1) == out


def test_sayi_degerleri():
    from essoru.extras import sayi_degerleri
    assert sayi_degerleri("Birinci sınıflar yurtta kalabilir mi?") == {1}
    assert sayi_degerleri("2. sınıf öğrencileri staj yapabilir mi?") == {2}
    assert sayi_degerleri("Bir dersi nasıl bırakırım?") == set()
    assert sayi_degerleri("Burs 4 yıl mı, 5 yıl mı?") == {4, 5}


def test_sayi_ve_ikame_artirmalari():
    from essoru.augment import number_change_negatives, substitution_negatives
    from essoru.extras import sayi_degerleri
    sorular = ["2. sınıf öğrencileri staj yapabilir mi?", "Burs ne zaman verilecek?",
               "Yurt ücreti ne kadar?", "Kütüphane kaçta açılıyor?"]
    sayi = number_change_negatives(sorular, 10, seed=1)
    assert len(sayi) == 1 and sayi[0][2] == 0 and sayi_degerleri(sayi[0][1]) != {2}
    ik = substitution_negatives(sorular, 10, seed=1)
    assert ik and all(y == 0 and a != b and len(a.split()) == len(b.split()) for a, b, y in ik)
    assert substitution_negatives(sorular, 10, seed=1) == ik


def test_tqp_kalip_sozlugu_ve_kapsama():
    from essoru.extras import kalip_kapsama, tqp_kaliplari
    ciftler = [("neden geldin", "niçin geldin")] * 3 + [("ne zaman gelir", "saat kaçta gelir")] * 3 + \
        [("bir şey", "başka şey")]
    s = tqp_kaliplari(ciftler, en_az=3)
    assert (("neden",), ("niçin",)) in s and (("ne", "zaman"), ("saat", "kaçta")) in s
    assert all(len(k) == 2 for k in s) and len(s) == 4
    assert kalip_kapsama("Burs neden yatmadı?", "Burs niçin yatmadı?", s) == 1.0
    assert kalip_kapsama("Burs ne zaman yatar?", "Burs saat kaçta yatar?", s) == 1.0
    assert kalip_kapsama("Burs neden yatmadı?", "Yurt neden yok?", s) == 0.0
    assert kalip_kapsama("Burs neden yatmadı?", "Burs neden yatmadı?", s) == 1.0
