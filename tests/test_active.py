import numpy as np

from essoru.pipeline.active_step import havuz, secim


def test_havuz_etiketli_ve_ilgisizleri_atar():
    train = [{"q1": "Burs ne zaman yatar?", "q2": "Burslar ne zaman yatırılır?", "grup": "g1"},
             {"q1": "Yurt ücreti ne kadar?", "q2": "Kütüphane kaçta açılır?", "grup": "g2"},
             {"q1": "Burs kimlere verilir?", "q2": "Yurt ücreti ne kadar?", "grup": "g2"}]
    h = havuz(train)
    ciftler = {frozenset(c) for c in h}
    assert frozenset(("Burs ne zaman yatar?", "Burslar ne zaman yatırılır?")) not in ciftler
    assert frozenset(("Burs kimlere verilir?", "Kütüphane kaçta açılır?")) in ciftler
    assert frozenset(("Burs ne zaman yatar?", "Burs kimlere verilir?")) in ciftler


def test_secim_esige_yakin_ve_cesitli():
    ciftler = [("a", "b"), ("a", "c"), ("a", "d"), ("e", "f")]
    p = np.array([0.5, 0.51, 0.49, 0.9])
    s = secim(ciftler, p, 0.5, n=3, soru_basina=2)
    assert s == [0, 1, 3]
