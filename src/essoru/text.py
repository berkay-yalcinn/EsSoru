"""Türkçe metin temizliği: küçük harf, noktalama ve boşluk düzeni."""

import re
import unicodedata

# Şapkalı harfler sade karşılıklarına iner.
_SAPKA = str.maketrans({"â": "a", "î": "i", "û": "u", "Â": "a", "Î": "i", "Û": "u"})
# Kesme işaretleri silinir, kelime birleşik kalır.
_KESME = re.compile(r"['’‘`´]")
# Sayıdan sonra gelen sıra noktası ve sayı içindeki virgül korunur.
_SIRA_NOKTA = re.compile(r"(?<=\d)\.(?=\s|$)")
_ONDALIK = re.compile(r"(?<=\d)[.,](?=\d)")
_NOKTALAMA = re.compile(r"[^\w\s\x00\x01]", flags=re.UNICODE)
_BOSLUK = re.compile(r"\s+")


def turkish_lower(s: str) -> str:
    """Türkçe kurala göre küçük harfe çevirir (I→ı, İ→i)."""
    s = unicodedata.normalize("NFC", s)
    s = s.replace("I", "ı").replace("İ", "i").lower()
    # İ'nin lower() sonrası bırakabileceği birleşik nokta silinir.
    return s.replace("̇", "")


def normalize(s: str) -> str:
    """Küçük harf, şapka, noktalama ve boşluk düzenini uygular."""
    s = turkish_lower(s).translate(_SAPKA)
    s = _KESME.sub("", s)
    s = _ONDALIK.sub(lambda m: "\x00" if m.group(0) == "," else "\x01", s)
    s = _SIRA_NOKTA.sub("\x01", s)
    s = s.replace("_", " ")
    s = _NOKTALAMA.sub(" ", s)
    s = s.replace("\x00", ",").replace("\x01", ".")
    return _BOSLUK.sub(" ", s).strip()


def words(s: str) -> list[str]:
    """Temizlenmiş metni kelimelere böler."""
    n = normalize(s)
    return n.split() if n else []
