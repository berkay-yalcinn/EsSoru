"""Ham veri dosyalarını sabit sürümle indirir ve SHA-256 ile doğrular."""

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from essoru.data import KAYNAKLAR, sha256_file  # noqa: E402
from essoru.paths import RAW  # noqa: E402


def indir(kaynak: dict, klasor: Path) -> str:
    hedef = klasor / kaynak["dosya"]
    if hedef.exists() and sha256_file(hedef) == kaynak["sha256"]:
        return "önbellekte"
    gecici = hedef.with_suffix(hedef.suffix + ".part")
    istek = urllib.request.Request(kaynak["url"], headers={"User-Agent": "essoru-veri-indirici"})
    with urllib.request.urlopen(istek, timeout=120) as yanit, open(gecici, "wb") as f:
        while True:
            parca = yanit.read(1 << 20)
            if not parca:
                break
            f.write(parca)
    ozet = sha256_file(gecici)
    if ozet != kaynak["sha256"]:
        gecici.unlink()
        raise RuntimeError(f"{kaynak['ad']}: SHA-256 uyuşmadı ({ozet})")
    gecici.replace(hedef)
    return "indirildi"


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    for k in KAYNAKLAR:
        print(f"{k['ad']:14s} {indir(k, RAW)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
