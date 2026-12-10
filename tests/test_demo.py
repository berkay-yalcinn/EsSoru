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
