import csv

from essoru.bpe import BPE, EOW
from essoru.morph import boundaries, boundary_scores, load_morph_set
from essoru.paths import DIAG

KUCUK = {"low": 5, "lower": 2, "newest": 6, "widest": 3}


def test_ilk_birlesmeler_klasik_ornek():
    b = BPE().train(KUCUK, vocab_size=100)
    assert b.merges[0] == ("e", "s")
    assert b.merges[1] == ("es", "t" + EOW)


def test_sozluk_boyutu_tutar():
    kelimeler = {f"kelime{i}": i + 1 for i in range(50)} | {"burslar": 30, "burslarım": 10, "burs": 40}
    b = BPE().train(kelimeler, vocab_size=60)
    assert len(b.vocab) == 60


def test_kelime_sonu_isareti():
    b = BPE().train(KUCUK, vocab_size=30)
    parcalar = b.encode_word("lowest")
    assert parcalar[-1].endswith(EOW)
    assert all(not p.endswith(EOW) for p in parcalar[:-1])


def test_kodla_coz_gidis_donus():
    b = BPE().train({"burs": 10, "yurt": 8, "nerede": 5, "başvuru": 4}, vocab_size=40)
    metin = "burs nerede başvuru qxz yurtlar"
    assert b.decode(b.encode(metin)) == metin
    ids = b.encode_ids(metin)
    assert all(isinstance(i, int) for i in ids)


def test_bilinmeyen_karakter_unk_olur():
    b = BPE().train({"abc": 3}, vocab_size=10)
    ids = b.encode_ids("abz")
    assert b.vocab["<unk>"] in ids


def test_kaydet_yukle(tmp_path):
    b = BPE().train(KUCUK, vocab_size=30)
    yol = tmp_path / "bpe.json"
    b.save(yol)
    c = BPE.load(yol)
    assert c.merges == b.merges
    assert c.vocab == b.vocab
    assert c.encode("lowest newer") == b.encode("lowest newer")


def test_belirlenimci():
    a = BPE().train(KUCUK, vocab_size=25)
    b = BPE().train(dict(reversed(list(KUCUK.items()))), vocab_size=25)
    assert a.merges == b.merges


def test_sinirlar():
    assert boundaries(["kitap", "lar", "ım", "dan"]) == {5, 8, 10}
    assert boundaries(["kitaplarımdan"]) == set()


def test_sinir_puani():
    altin = {"kitaplarımdan": ["kitap", "lar", "ım", "dan"]}
    tahmin = {"kitaplarımdan": ["kitap", "larım", "dan"]}
    p, r, f, tam = boundary_scores(altin, tahmin)
    assert p == 1.0
    assert abs(r - 2 / 3) < 1e-9
    assert tam == 0.0


def test_morfem_seti_tutarli():
    ornekler = load_morph_set(DIAG / "morfem.tsv")
    assert len(ornekler) >= 100
    with open(DIAG / "morfem.tsv", encoding="utf-8") as f:
        for satir in csv.DictReader(f, delimiter="\t"):
            assert satir["bolme"].replace("|", "") == satir["kelime"]
            assert satir["tur"]


def test_nadir_karakter_esigi():
    kelimeler = {"burs": 50, "yurt": 40, "漢字": 1}
    b = BPE().train(kelimeler, vocab_size=30, min_char_freq=5)
    assert "漢" not in b.vocab
    assert b.vocab["<unk>"] in b.encode_ids("漢字")


def test_birlestirme_adimlari_harflerden_son_parcalara():
    from essoru.bpe import BPE

    b = BPE().train({"burs": 10, "burslar": 5, "kurs": 3}, vocab_size=40)
    adimlar = b.merge_steps("burslar")
    assert adimlar[0] == ["b", "u", "r", "s", "l", "a", "r</w>"]
    assert adimlar[-1] == b.encode_word("burslar")
    assert all(len(x) > len(y) for x, y in zip(adimlar, adimlar[1:]))
