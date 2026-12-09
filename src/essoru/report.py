"""Rapor yardımcıları: virgüllü sayı biçimi ve Markdown tablosu."""

import math


def fmt(x, basamak: int = 3) -> str:
    """Sayıyı ondalık ayırıcı virgül olacak biçimde yazar."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return f"{x:,}".replace(",", ".")
    return f"{x:.{basamak}f}".replace(".", ",")


def aralik(orta, alt, ust, basamak: int = 3) -> str:
    """Değeri ve güven aralığını '0,812 [0,78–0,84]' biçiminde yazar."""
    return f"{fmt(orta, basamak)} [{fmt(alt, basamak)}–{fmt(ust, basamak)}]"


def md_table(basliklar: list[str], satirlar: list[list]) -> str:
    """Basit Markdown tablosu üretir."""
    def hucre(v):
        if isinstance(v, float):
            return fmt(v)
        if isinstance(v, int) and not isinstance(v, bool):
            return fmt(v)
        return str(v)
    ust = "| " + " | ".join(basliklar) + " |"
    cizgi = "|" + "|".join("---" for _ in basliklar) + "|"
    govde = ["| " + " | ".join(hucre(v) for v in s) + " |" for s in satirlar]
    return "\n".join([ust, cizgi] + govde)
