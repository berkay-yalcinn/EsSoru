import numpy as np

from essoru.embedding import SubwordEmbedding, fnv1a, sgns_batch, char_ngrams
from essoru.gradcheck import numeric_grad


def test_fnv1a_bilinen():
    # FNV-1a 32 bit, boş girdi ofset değerini verir.
    assert fnv1a("") == 2166136261
    assert fnv1a("a") == 0xE40C292C


def test_harf_ngramlari():
    g = char_ngrams("ev", 3, 4)
    assert g == ["<ev", "ev>", "<ev>"]


def _rastgele_toplu(r, n_in=12, n_out=7, d=5, B=4, L=3, K=3):
    W_in = r.normal(0, 0.5, (n_in, d))
    W_out = r.normal(0, 0.5, (n_out, d))
    W_in[-1] = 0.0  # dolgu satırı
    sub = r.integers(0, n_in - 1, (B, L))
    sub[0, 2] = n_in - 1
    cnt = (sub != n_in - 1).sum(1).astype(float)
    hedef = r.integers(0, n_out, (B, K + 1))
    etiket = np.zeros((B, K + 1))
    etiket[:, 0] = 1.0
    return W_in, W_out, sub, cnt, hedef, etiket


def _yogun_gradyan(W_in, W_out, sub, cnt, hedef, etiket):
    _, g_sub, g_U = sgns_batch(W_in, W_out, sub, cnt, hedef, etiket)
    dW_in = np.zeros_like(W_in)
    dW_out = np.zeros_like(W_out)
    pad = W_in.shape[0] - 1
    B, L = sub.shape
    for b in range(B):
        for l in range(L):
            if sub[b, l] != pad:
                dW_in[sub[b, l]] += g_sub[b]
    np.add.at(dW_out, hedef.ravel(), g_U.reshape(-1, W_out.shape[1]))
    return dW_in, dW_out


def test_skipgram_gradyan_sayisal_turevle_ayni():
    r = np.random.default_rng(0)
    W_in, W_out, sub, cnt, hedef, etiket = _rastgele_toplu(r)
    dW_in, dW_out = _yogun_gradyan(W_in, W_out, sub, cnt, hedef, etiket)

    def kayip_in(w):
        return sgns_batch(w, W_out, sub, cnt, hedef, etiket)[0]

    def kayip_out(w):
        return sgns_batch(W_in, w, sub, cnt, hedef, etiket)[0]

    n_in = numeric_grad(kayip_in, W_in.copy())
    n_out = numeric_grad(kayip_out, W_out.copy())
    n_in[-1] = 0.0
    assert np.max(np.abs(n_in - dW_in)) < 1e-6
    assert np.max(np.abs(n_out - dW_out)) < 1e-6


def _oyuncak_korpus():
    r = np.random.default_rng(3)
    a = ["burs", "burslar", "bursu", "burstan"]
    b = ["yurt", "yurtlar", "yurdu", "yurttan"]
    cumleler = []
    for _ in range(600):
        cumleler.append([a[r.integers(4)], "başvuru", "nereye", "yapılır"])
        cumleler.append([b[r.integers(4)], "odası", "nerede", "bulunur"])
    return cumleler


def test_egitim_kaybi_duser_ve_komsular_anlamli():
    m = SubwordEmbedding(dim=16, window=2, negatives=3, epochs=6, lr=0.05, subsample=0.0,
                         min_count=1, buckets=5000, batch=64, seed=1)
    gecmis = m.fit(_oyuncak_korpus())
    assert gecmis[-1] < gecmis[0]
    assert m.W_in.dtype == np.float32
    kom = [w for w, _ in m.most_similar("burslar", k=3)]
    assert any(w.startswith("burs") for w in kom)


def test_soz_disi_kelime_alt_parcayla_vektor_alir():
    m = SubwordEmbedding(dim=8, window=2, negatives=2, epochs=1, subsample=0.0, min_count=1,
                         buckets=1000, batch=32, seed=0)
    m.fit(_oyuncak_korpus())
    assert m.word_vector("burslarımız") is not None
    assert m.word_vector("") is None


def test_ayni_seed_ayni_sonuc():
    k = _oyuncak_korpus()[:200]
    a = SubwordEmbedding(dim=8, epochs=1, min_count=1, buckets=1000, batch=32, seed=5, subsample=0.0)
    b = SubwordEmbedding(dim=8, epochs=1, min_count=1, buckets=1000, batch=32, seed=5, subsample=0.0)
    a.fit(k)
    b.fit(k)
    assert np.array_equal(a.W_in, b.W_in)


def test_kaydet_yukle(tmp_path):
    m = SubwordEmbedding(dim=8, epochs=1, min_count=1, buckets=1000, batch=32, seed=0, subsample=0.0)
    m.fit(_oyuncak_korpus()[:100])
    m.save(tmp_path / "emb")
    y = SubwordEmbedding.load(tmp_path / "emb")
    assert np.allclose(y.word_vector("burs"), m.word_vector("burs"))
    assert np.allclose(y.word_vector("burslarımız"), m.word_vector("burslarımız"))


def test_toplu_ici_tekrar_olcegi():
    m = SubwordEmbedding(tekrar="ortalama")
    assert np.allclose(m._olcek(np.array([1, 1, 2, 1]), 4), [1 / 3, 1 / 3, 1.0, 1 / 3])
    m = SubwordEmbedding(tekrar="karekok")
    assert np.allclose(m._olcek(np.array([1, 1, 2, 1, 1]), 4), [0.5, 0.5, 1.0, 0.5, 0.5])
    m = SubwordEmbedding(tekrar="toplam")
    assert np.allclose(m._olcek(np.array([1, 1]), 4), [1.0, 1.0])


def test_cokme_yok():
    m = SubwordEmbedding(dim=16, window=2, negatives=3, epochs=4, lr=0.5, subsample=0.0, min_count=1,
                         buckets=5000, batch=64, seed=1, tekrar="ortalama")
    m.fit(_oyuncak_korpus())
    M = m.vocab_matrix()
    ort = (M @ M.T)[np.triu_indices(len(M), 1)].mean()
    assert ort < 0.9
