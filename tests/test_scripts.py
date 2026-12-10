import subprocess
import sys
from pathlib import Path

import pytest

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "scripts"))


def test_run_all_kuru_calisma():
    r = subprocess.run([sys.executable, str(KOK / "scripts" / "run_all.py"), "--dry-run"], capture_output=True,
                       text=True, encoding="utf-8")
    assert r.returncode == 0
    satirlar = [s for s in r.stdout.splitlines() if s.strip()]
    adlar = [s.split()[1] for s in satirlar]
    assert adlar == ["indir", "hazirla", "tokenizer", "embedding", "soru_vektoru", "siniflandirici", "hiz", "aktif", "test"]


def test_test_betigi_rapor_varsa_calismaz(tmp_path, monkeypatch, capsys):
    import final_test
    rapor = tmp_path / "test_sonuc.md"
    rapor.write_text("önceki sonuç", encoding="utf-8")
    monkeypatch.setattr(final_test, "RAPOR", rapor)

    def yasak():
        pytest.fail("test kümesi ikinci kez yüklendi")

    monkeypatch.setattr(final_test, "load_predictor", yasak)
    monkeypatch.setattr(final_test, "pairs", lambda *a, **k: yasak())
    assert final_test.main() == 0
    assert rapor.read_text(encoding="utf-8") == "önceki sonuç"
    assert "ikinci kez" in capsys.readouterr().out


def test_colab_defteri_testi_kullanmaz():
    import json
    from pathlib import Path

    nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "essoru_colab.ipynb").read_text("utf-8"))
    kod = "\n".join("".join(h["source"]) for h in nb["cells"] if h["cell_type"] == "code")
    assert "run_all.py" in kod and "launch(" in kod
    assert "--test-kumesini-kullan" not in kod and "final_test" not in kod
    assert all(h.get("outputs", []) == [] for h in nb["cells"] if h["cell_type"] == "code")
