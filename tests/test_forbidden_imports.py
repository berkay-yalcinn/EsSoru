import textwrap
from pathlib import Path

from tools.check_forbidden_imports import check_file, check_tree


def _yaz(tmp_path, ad, kod):
    p = tmp_path / ad
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(kod), encoding="utf-8")
    return p


def test_numpy_ve_stdlib_serbest(tmp_path):
    p = _yaz(tmp_path, "src/essoru/bpe.py", "import json\nimport numpy as np\nfrom essoru import text\n")
    assert check_file(p, tmp_path) == []


def test_yasak_kutuphane_yakalanir(tmp_path):
    p = _yaz(tmp_path, "src/essoru/emb.py", "import torch\nfrom sklearn.metrics import roc_auc_score\n")
    hatalar = check_file(p, tmp_path)
    assert len(hatalar) == 2


def test_pandas_yalnizca_muaf_dosyada(tmp_path):
    p1 = _yaz(tmp_path, "src/essoru/data.py", "import pandas as pd\n")
    p2 = _yaz(tmp_path, "src/essoru/features.py", "import pandas as pd\n")
    p3 = _yaz(tmp_path, "scripts/prepare_veri.py", "import pandas\n")
    assert check_file(p1, tmp_path) == []
    assert check_file(p3, tmp_path) == []
    assert len(check_file(p2, tmp_path)) == 1


def test_muaf_dosyada_da_nlp_yasak(tmp_path):
    p = _yaz(tmp_path, "src/essoru/data.py", "from transformers import AutoTokenizer\n")
    assert len(check_file(p, tmp_path)) == 1


def test_dinamik_import_yakalanir(tmp_path):
    p = _yaz(tmp_path, "src/essoru/x.py", "import importlib\nm = importlib.import_module('gensim')\n")
    assert len(check_file(p, tmp_path)) == 1


def test_grafik_ve_demo_izinleri(tmp_path):
    p1 = _yaz(tmp_path, "src/essoru/plots.py", "import matplotlib.pyplot as plt\n")
    p2 = _yaz(tmp_path, "src/essoru/demo.py", "import gradio as gr\n")
    p3 = _yaz(tmp_path, "src/essoru/bpe.py", "import gradio\n")
    assert check_file(p1, tmp_path) == []
    assert check_file(p2, tmp_path) == []
    assert len(check_file(p3, tmp_path)) == 1


def test_depo_temiz():
    kok = Path(__file__).resolve().parents[1]
    assert check_tree(kok) == []
