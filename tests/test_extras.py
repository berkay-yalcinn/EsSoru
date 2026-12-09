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
