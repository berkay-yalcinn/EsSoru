import numpy as np

from essoru.demo import benzer_sorular, on_eleme


class _Sahte:
    esik = 0.5

    def score(self, ciftler):
        return np.array([0.9 if "burs" in b.lower() else 0.1 for _, b in ciftler])


def test_on_eleme_ortak_kelimesi_olanlari_one_alir():
    havuz = ["Yurt ücreti ne kadar?", "Burs ne zaman yatar?", "Burslar kimlere verilir?"]
    sec = on_eleme("burs ne zaman yatırılır", havuz, n=2)
    assert sec[0] == "Burs ne zaman yatar?" and len(sec) == 2


def test_benzer_sorular_sirali_ve_esik_isaretli():
    havuz = ["Yurt ücreti ne kadar?", "Burs ne zaman yatar?", "Burs başvurusu nereye yapılır?"]
    out = benzer_sorular("Burs ne zaman yatırılır?", havuz, _Sahte(), n=3)
    assert [s for s, _, _ in out][:2] == sorted([s for s, _, _ in out][:2])
    assert out[0][1] == 0.9 and out[0][2] == "aynı" and out[-1][2] == "farklı"
    assert all(out[i][1] >= out[i + 1][1] for i in range(len(out) - 1))


def test_benzer_sorular_ayni_soruyu_atar():
    havuz = ["Burs ne zaman yatar?", "Burs nereye yatar?"]
    out = benzer_sorular("burs ne zaman yatar", havuz, _Sahte(), n=5)
    assert [s for s, _, _ in out] == ["Burs nereye yatar?"]


def _ornek_sonuc(**degis):
    r = {"q1": "Burs <b>ne</b> zaman?", "q2": "Burs ne zaman yatar?",
         "words1": [{"word": "burs", "pieces": ["burs"], "steps": [["b", "u", "r", "s"], ["burs"]],
                     "vector": [0.1, -0.2, 0.3, 0.0]}],
         "words2": [{"word": "burs", "pieces": ["burs"], "steps": [["burs"]], "vector": [0.1, -0.2, 0.3, 0.0]}],
         "vector1": [0.1, 0.2, 0.3, 0.4, 0.5], "vector2": [0.1, 0.2, 0.3, 0.4, 0.5],
         "piece_score": 70, "vector_score": 80, "align_score": 60, "meaning_score": 90, "threshold_score": 24,
         "same": True, "short": False, "tavan": False, "types1": ["zaman"], "types2": ["zaman"],
         "diff1": [], "diff2": ["yatar"], "numbers1": [], "numbers2": [], "number_mismatch": False,
         "negation_mismatch": False, "shared": ["burs"]}
    r.update(degis)
    return r


def test_sayfa_bes_adim_ve_kacis():
    from essoru.demo import render_html

    h = render_html(_ornek_sonuc())
    assert h.count('class="kart"') == 5 and "%90" in h
    assert "<b>ne</b>" not in h.replace("<b>burs</b>", "")


def test_nedenler_ve_yorum():
    from essoru.demo import commentary, reasons

    k = [t for t, _ in reasons(_ornek_sonuc(types2=["yer"], negation_mismatch=True))]
    assert k[0] == "kotu" and k.count("kotu") >= 2
    y = commentary(_ornek_sonuc(same=False, meaning_score=10, shared=[], piece_score=5, vector_score=10))
    assert "farklı" in y


def test_logo_ve_ornekler():
    from essoru.demo import EXAMPLES, LOGO_FILE

    assert LOGO_FILE.exists() and len(EXAMPLES) == 10
