"""Zincir adımlarının ortak yardımcıları: önbellek anahtarı, seçim kaydı, val değerlendirmesi."""

import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from essoru.metrics import bootstrap_ci, controlled_auc, roc_auc
from essoru.paths import ART

ORTUSME_SINIRLARI = [0.10, 0.20, 0.35]
SECIM_DOSYASI = ART / "secimler.json"


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def config_hash(d: dict) -> str:
    return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def secim_oku() -> dict:
    return json.loads(SECIM_DOSYASI.read_text(encoding="utf-8")) if SECIM_DOSYASI.exists() else {}


def secim_yaz(anahtar: str, deger) -> None:
    s = secim_oku()
    s[anahtar] = deger
    SECIM_DOSYASI.parent.mkdir(parents=True, exist_ok=True)
    SECIM_DOSYASI.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def jaccard(n1: str, n2: str) -> float:
    a, b = set(n1.split()), set(n2.split())
    return len(a & b) / len(a | b) if a | b else 0.0


def score_report(y, s, ortusme, seed: int = 0, n_boot: int = 1000) -> dict:
    """ROC-AUC, bootstrap aralığı ve kontrollü AUC."""
    y, s = np.asarray(y), np.asarray(s)
    auc = roc_auc(y, s)
    lo, hi = bootstrap_ci(roc_auc, y, s, n=n_boot, seed=seed)
    k, dilim = controlled_auc(y, s, ortusme, ORTUSME_SINIRLARI)
    return {"auc": auc, "auc_alt": lo, "auc_ust": hi, "kontrollu_auc": k, "dilimler": dilim}


def paralel(fn, isler: list, en_fazla: int | None = None) -> list:
    """İşleri ayrı süreçlerde çalıştırır; her süreçte NumPy tek iş parçacığıyla çalışır."""
    if len(isler) <= 1:
        return [fn(i) for i in isler]
    n = min(len(isler), en_fazla or os.cpu_count() or 1)
    with get_context("spawn").Pool(n, initializer=_tek_cekirdek) as havuz:
        return havuz.map(fn, isler, chunksize=1)


def _tek_cekirdek() -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


class Zamanlayici:
    """Adım sürelerini ölçer."""

    def __init__(self):
        self.t0 = time.perf_counter()

    def gecen(self) -> float:
        return time.perf_counter() - self.t0


def write_report(yol: Path, metin: str) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(metin.rstrip() + "\n", encoding="utf-8", newline="\n")
