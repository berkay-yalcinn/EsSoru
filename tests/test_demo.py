import inspect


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

    assert LOGO_FILE.exists() and len(EXAMPLES) == 20
    assert len({tuple(e) for e in EXAMPLES}) == 20


def test_arayuzde_yalnizca_karsilastirma():
    import essoru.demo as d

    kaynak = inspect.getsource(d.arayuz)
    assert "Benzer soru" not in kaynak and "Kelime" not in kaynak
    assert not hasattr(d, "benzer_sorular") and not hasattr(d, "kelime_html")
