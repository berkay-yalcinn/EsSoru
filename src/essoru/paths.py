"""Proje klasör yolları."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROC = DATA / "processed"
ART = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "grafikler"
DIAG = ROOT / "diagnostics"
SEED = 42
