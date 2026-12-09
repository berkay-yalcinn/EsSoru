"""Doğal dil işleme kodunda yasak kütüphane kullanımını denetler.

Kural: NLP kodu yalnızca standart kütüphane ve NumPy kullanır; veri hazırlama dosyaları muaftır.
"""

import ast
import sys
from pathlib import Path

YASAK = {
    "torch", "tensorflow", "keras", "jax", "tokenizers", "sentencepiece",
    "transformers", "nltk", "gensim", "fasttext", "sklearn", "spacy",
    "torchtext", "huggingface_hub", "datasets", "scipy", "flair", "zemberek",
}
# Hazır ağırlık yükleme belirtisi sayılan çağrılar.
SUPHELI_CAGRI = {"from_pretrained", "load_word2vec_format", "load_facebook_model"}
PAKET = "essoru"
DENETLENEN_KLASORLER = ("src", "scripts", "tools", "tests")


def _muaf_mi(goreli: str) -> bool:
    """Veri indirme ve hazırlama dosyaları muaf alandır."""
    ad = goreli.split("/")[-1]
    if goreli == f"src/{PAKET}/data.py":
        return True
    return goreli.startswith("scripts/") and (ad.startswith("download_") or ad.startswith("prepare_"))


def _izinli_ekler(goreli: str) -> set[str]:
    """Dosyaya özel ek izinler."""
    ad = goreli.split("/")[-1]
    if goreli.startswith("tests/"):
        return {"pytest", "pandas", "matplotlib"}
    if ad == "plots.py" or goreli.startswith("scripts/"):
        return {"matplotlib"}
    if ad == "demo.py":
        return {"gradio"}
    return set()


def _modulleri_bul(agac: ast.AST) -> list[tuple[int, str]]:
    """Statik ve dinamik importları satır numarasıyla döndürür."""
    bulunan = []
    for dugum in ast.walk(agac):
        if isinstance(dugum, ast.Import):
            for a in dugum.names:
                bulunan.append((dugum.lineno, a.name.split(".")[0]))
        elif isinstance(dugum, ast.ImportFrom):
            if dugum.level == 0 and dugum.module:
                bulunan.append((dugum.lineno, dugum.module.split(".")[0]))
        elif isinstance(dugum, ast.Call):
            ad = getattr(dugum.func, "attr", None) or getattr(dugum.func, "id", None)
            if ad in ("import_module", "__import__") and dugum.args:
                ilk = dugum.args[0]
                if isinstance(ilk, ast.Constant) and isinstance(ilk.value, str):
                    bulunan.append((dugum.lineno, ilk.value.split(".")[0]))
    return bulunan


def _supheli_cagrilar(agac: ast.AST) -> list[tuple[int, str]]:
    bulunan = []
    for dugum in ast.walk(agac):
        if isinstance(dugum, ast.Attribute) and dugum.attr in SUPHELI_CAGRI:
            bulunan.append((dugum.lineno, dugum.attr))
    return bulunan


def check_file(yol: Path, kok: Path) -> list[str]:
    """Tek dosyayı denetler, hata metinlerini döndürür."""
    goreli = yol.resolve().relative_to(kok.resolve()).as_posix()
    agac = ast.parse(yol.read_text(encoding="utf-8"), filename=str(yol))
    yerel = {p.stem for p in yol.parent.glob("*.py")} | {PAKET, "tools", "tests", "scripts"}
    if goreli.startswith("tests/"):
        # Testler betikleri modül olarak içe aktarabilir; betikler ayrıca denetlenir.
        yerel |= {p.stem for p in (kok / "scripts").glob("*.py")}
    std = set(sys.stdlib_module_names)
    muaf = _muaf_mi(goreli)
    izin = std | {"numpy", "__future__"} | yerel | _izinli_ekler(goreli)
    hatalar = []
    for satir, mod in _modulleri_bul(agac):
        if mod in YASAK:
            hatalar.append(f"{goreli}:{satir}: yasak kütüphane '{mod}'")
        elif not muaf and mod not in izin:
            hatalar.append(f"{goreli}:{satir}: izin dışı kütüphane '{mod}'")
    for satir, ad in _supheli_cagrilar(agac):
        hatalar.append(f"{goreli}:{satir}: hazır ağırlık yükleme belirtisi '{ad}'")
    return hatalar


def check_tree(kok: Path) -> list[str]:
    """Depodaki denetlenen klasörlerin tamamını tarar."""
    hatalar = []
    for klasor in DENETLENEN_KLASORLER:
        for yol in sorted((kok / klasor).rglob("*.py")):
            if yol.name == "check_forbidden_imports.py" or "test_forbidden_imports" in yol.name:
                continue
            hatalar.extend(check_file(yol, kok))
    return hatalar


def main() -> int:
    kok = Path(__file__).resolve().parents[1]
    hatalar = check_tree(kok)
    for h in hatalar:
        print(h)
    print("yasak import denetimi:", "temiz" if not hatalar else f"{len(hatalar)} hata")
    return 1 if hatalar else 0


if __name__ == "__main__":
    sys.exit(main())
