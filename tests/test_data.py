import hashlib

import pandas as pd

from essoru.data import (
    clean_pairs, group_split, leakage_table, sha256_file, filter_aux_sentences,
)


def _df(satirlar):
    return pd.DataFrame(satirlar, columns=["q1", "q2", "label"])


def test_sha256(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes(b"essoru")
    assert sha256_file(p) == hashlib.sha256(b"essoru").hexdigest()


def test_temizlik_kurallari():
    df = _df([
        ("Burs var mı?", "burs var mı", 1),           # kendisiyle eş
        ("Yurt nerede?", "Yurt nerededir?", 1),
        ("yurt nerededir", "Yurt nerede", 1),         # tekrar (ters sıra)
        ("Okul kaçta açılır?", "Okul ne zaman açılır?", 1),
        ("Okul ne zaman açılır?", "okul kaçta açılır", 0),  # çelişki
        ("Burs ne zaman?", "Yurt ne zaman?", 0),
    ])
    temiz, sayac = clean_pairs(df)
    assert len(temiz) == 2
    assert sayac["kendisiyle"] == 1
    assert sayac["tekrar"] == 1
    assert sayac["celiski_cift"] == 1
    assert set(temiz.columns) >= {"q1", "q2", "label", "n1", "n2"}


def _zincir_df():
    satir = []
    for g in range(40):
        for i in range(3):
            satir.append((f"konu{g} soru{i}", f"konu{g} soru{i + 1}", i % 2))
    return _df(satir)


def test_grup_ayirma_sizintisiz():
    temiz, _ = clean_pairs(_zincir_df())
    bol = group_split(temiz, seed=7, oranlar=(0.8, 0.1, 0.1))
    sorular = {}
    for ad, d in bol.items():
        sorular[ad] = set(d.n1) | set(d.n2)
    assert not (sorular["train"] & sorular["val"])
    assert not (sorular["train"] & sorular["test"])
    assert not (sorular["val"] & sorular["test"])
    toplam = sum(len(d) for d in bol.values())
    assert toplam == len(temiz)
    assert abs(len(bol["train"]) / toplam - 0.8) < 0.05


def test_grup_ayirma_tekrarlanabilir():
    temiz, _ = clean_pairs(_zincir_df())
    a = group_split(temiz, seed=3)
    b = group_split(temiz, seed=3)
    assert list(a["val"].n1) == list(b["val"].n1)


def test_sizinti_tablosu():
    temiz, _ = clean_pairs(_zincir_df())
    bol = group_split(temiz, seed=1)
    tablo = leakage_table(bol)
    assert set(tablo["ortak_soru"]) == {0}


def test_yardimci_cumle_suzgeci():
    yasak = {"burs ne zaman verilir"}
    cumleler = ["Burs ne zaman verilir?", "Yurt nerede?"]
    assert filter_aux_sentences(cumleler, yasak) == ["Yurt nerede?"]


KENET_ORNEK = """<?xml version="1.0" encoding="UTF-8"?>
<LexicalResource><Lexicon id="kenet">
<LexicalEntry id="e1"><Lemma writtenForm="Açılmak" partOfSpeech="v"/><Sense id="s1" synset="S1"/></LexicalEntry>
<LexicalEntry id="e2"><Lemma writtenForm="kapanmak" partOfSpeech="v"/><Sense id="s2" synset="S2"/></LexicalEntry>
<LexicalEntry id="e3"><Lemma writtenForm="iki kelime" partOfSpeech="n"/><Sense id="s3" synset="S3"/></LexicalEntry>
<LexicalEntry id="e4"><Lemma writtenForm="ücret" partOfSpeech="n"/><Sense id="s4" synset="S4"/></LexicalEntry>
<LexicalEntry id="e5"><Lemma writtenForm="harç" partOfSpeech="n"/><Sense id="s5" synset="S4"/></LexicalEntry>
<Synset id="S1" partOfSpeech="v"><SynsetRelation relType="antonym" target="S2"/></Synset>
<Synset id="S2" partOfSpeech="v"/>
<Synset id="S4" partOfSpeech="n"><SynsetRelation relType="hypernym" target="S1"/></Synset>
</Lexicon></LexicalResource>"""


def test_kenet_okuma(tmp_path):
    from essoru.data import load_kenet
    yol = tmp_path / "kenet.xml"
    yol.write_text(KENET_ORNEK, encoding="utf-8")
    lemma, zit = load_kenet(yol)
    assert set(map(tuple, lemma[["lemma", "synset"]].values)) == {("açılmak", "S1"), ("kapanmak", "S2"),
                                                                ("ücret", "S4"), ("harç", "S4")}
    assert set(map(tuple, zit.values)) == {("S1", "S2")}
