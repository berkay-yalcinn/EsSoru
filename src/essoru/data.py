"""Veri indirme kaydı, temizlik, grup bazlı ayırma ve sızıntı denetimi (muaf alan)."""

import hashlib
import io
import random
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from essoru.text import normalize, turkish_lower, words

# Ham kaynaklar sabit sürüm ve SHA-256 ile tutulur.
KAYNAKLAR = [
    {
        "ad": "turkqp",
        "dosya": "TurkQP.csv",
        "url": "https://raw.githubusercontent.com/savasy/QuestionParaphrasesForTurkish/"
               "b1af65bb9dfb809d8dedfc8daf54f4675f4d7f8b/TurkQP.csv",
        "sha256": "bbf58dca9ba1c241ca28187c4f5c8e1e9efd0272dcd6acf8d31b75df2386a1ca",
        "lisans": "depoda lisans belirtilmemiş; yalnızca araştırma amaçlı yerel kullanım",
    },
    {
        "ad": "tqp_train",
        "dosya": "tqp_train.csv",
        "url": "https://raw.githubusercontent.com/monatis/tqp/"
               "d0c9651fcf6da2f1a6e8dff71d734446f8761521/data/v0.1/tqp_train.csv",
        "sha256": "c8b160fab3edc6187f164d8391417857b847ee93fe019d12cb033957fe297c65",
        "lisans": "TaPaCo türevi (CC BY 2.0)",
    },
    {
        "ad": "tqp_dev",
        "dosya": "tqp_dev.csv",
        "url": "https://raw.githubusercontent.com/monatis/tqp/"
               "d0c9651fcf6da2f1a6e8dff71d734446f8761521/data/v0.1/tqp_dev.csv",
        "sha256": "70f4137b7fc2d85c04fb6a8d6654053e8f97b790babb49a077828598685fef53",
        "lisans": "TaPaCo türevi (CC BY 2.0)",
    },
    {
        "ad": "leipzig_web",
        "dosya": "tur-tr_web_2019_100K.tar.gz",
        "url": "https://downloads.wortschatz-leipzig.de/corpora/tur-tr_web_2019_100K.tar.gz",
        "sha256": "0a227400af4206fbcbd78c87a9278e3e7a6b6c8052f2131e50cbc4a6771a2bc8",
        "lisans": "CC BY 4.0",
    },
    {
        "ad": "leipzig_news",
        "dosya": "tur_news_2024_100K.tar.gz",
        "url": "https://downloads.wortschatz-leipzig.de/corpora/tur_news_2024_100K.tar.gz",
        "sha256": "3e1c7ce5868f0d4cf8f2c1a74ac6d103f9fe76e491d30285e77f41a3a42e1c6a",
        "lisans": "CC BY 4.0",
    },
    {
        "ad": "leipzig_wiki",
        "dosya": "tur_wikipedia_2021_100K.tar.gz",
        "url": "https://downloads.wortschatz-leipzig.de/corpora/tur_wikipedia_2021_100K.tar.gz",
        "sha256": "732122ae3d9bec3b9a9781d773825301705c1e84cd1f14e242a50855bb49e56c",
        "lisans": "CC BY 4.0",
    },
    {
        "ad": "tapaco",
        "dosya": "tapaco_v1.0.zip",
        "url": "https://zenodo.org/api/records/3707949/files/tapaco_v1.0.zip/content",
        "sha256": "b8463e8087df02ad1a077a12b8316a29fb1e2f3a8dac328841044611e75c67ff",
        "lisans": "CC BY 2.0",
    },
    {
        "ad": "kenet",
        "dosya": "kenet.xml",
        "url": "https://raw.githubusercontent.com/StarlangSoftware/TurkishWordNet/"
               "89fee78195cac782010655cf1d04bae800c83fa5/kenet.xml",
        "sha256": "4023b4f815dcae78171c69d26e6f31aae3ba70c98fb2e44919a09e87d673d66c",
        "lisans": "GPL-3.0 (yalnızca yerel kullanım, dağıtılmaz)",
    },
]

LEIPZIG = {"web": "tur-tr_web_2019_100K", "news": "tur_news_2024_100K", "wiki": "tur_wikipedia_2021_100K"}


def sha256_file(yol: Path) -> str:
    """Dosyanın SHA-256 özetini döndürür."""
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


# ---------- TurkQP temizliği ----------

def clean_pairs(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Kendisiyle eşleşen, tekrar eden ve çelişkili çiftleri atar."""
    d = df.copy()
    d["q1"] = d["q1"].astype(str)
    d["q2"] = d["q2"].astype(str)
    d["label"] = d["label"].astype(int)
    d["n1"] = d["q1"].map(normalize)
    d["n2"] = d["q2"].map(normalize)
    sayac = {"ham": len(d)}
    kendi = d["n1"] == d["n2"]
    sayac["kendisiyle"] = int(kendi.sum())
    d = d[~kendi]
    d["anahtar"] = [tuple(sorted(x)) for x in zip(d["n1"], d["n2"])]
    etiket_sayisi = d.groupby("anahtar")["label"].nunique()
    celiskili = set(etiket_sayisi[etiket_sayisi > 1].index)
    sayac["celiski_cift"] = len(celiskili)
    sayac["celiski_satir"] = int(d["anahtar"].isin(celiskili).sum())
    d = d[~d["anahtar"].isin(celiskili)]
    once = len(d)
    d = d.drop_duplicates("anahtar", keep="first")
    sayac["tekrar"] = once - len(d)
    sayac["temiz"] = len(d)
    return d.drop(columns=["anahtar"]).reset_index(drop=True), sayac


def _gruplar(df: pd.DataFrame) -> dict[str, str]:
    """Çiftlerle bağlı soruları birleşim-bul ile gruplar."""
    ebeveyn: dict[str, str] = {}

    def bul(x):
        ebeveyn.setdefault(x, x)
        while ebeveyn[x] != x:
            ebeveyn[x] = ebeveyn[ebeveyn[x]]
            x = ebeveyn[x]
        return x

    for a, b in zip(df["n1"], df["n2"]):
        ra, rb = bul(a), bul(b)
        if ra != rb:
            ebeveyn[max(ra, rb)] = min(ra, rb)
    return {q: bul(q) for q in list(ebeveyn)}


def group_split(df: pd.DataFrame, seed: int = 42, oranlar=(0.8, 0.1, 0.1)) -> dict[str, pd.DataFrame]:
    """Bağlı soru gruplarını bütün halinde train/val/test bölümlerine dağıtır."""
    kok = _gruplar(df)
    d = df.copy()
    d["grup"] = d["n1"].map(kok)
    boyut = d.groupby("grup").size()
    sirali = sorted(boyut.index)
    random.Random(seed).shuffle(sirali)
    adlar = ["train", "val", "test"]
    hedef = [o * len(d) for o in oranlar]
    mevcut = [0, 0, 0]
    atama = {}
    # Büyük gruplar önce yerleşir; sıra karışık listeden gelir.
    for g in sorted(sirali, key=lambda g: -boyut[g]):
        i = min(range(3), key=lambda k: (mevcut[k] + boyut[g]) / hedef[k])
        atama[g] = adlar[i]
        mevcut[i] += boyut[g]
    d["bolum"] = d["grup"].map(atama)
    return {ad: d[d["bolum"] == ad].drop(columns=["bolum"]).reset_index(drop=True) for ad in adlar}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def leakage_table(bol: dict[str, pd.DataFrame], yakin_esik: float = 0.8) -> pd.DataFrame:
    """Bölümler arası ortak soru, ortak çift ve yakın kopya sayılarını çıkarır."""
    sorular = {ad: set(d["n1"]) | set(d["n2"]) for ad, d in bol.items()}
    ciftler = {ad: {tuple(sorted(x)) for x in zip(d["n1"], d["n2"])} for ad, d in bol.items()}
    kelime = {ad: {q: set(q.split()) for q in s} for ad, s in sorular.items()}
    satirlar = []
    adlar = list(bol)
    for i in range(len(adlar)):
        for j in range(i + 1, len(adlar)):
            a, b = adlar[i], adlar[j]
            yakin = 0
            for qa, wa in kelime[a].items():
                if any(_jaccard(wa, wb) >= yakin_esik for wb in kelime[b].values()):
                    yakin += 1
            satirlar.append({
                "bolumler": f"{a}-{b}",
                "ortak_soru": len(sorular[a] & sorular[b]),
                "ortak_cift": len(ciftler[a] & ciftler[b]),
                "yakin_kopya_soru": yakin,
            })
    return pd.DataFrame(satirlar)


def filter_aux_sentences(cumleler: list[str], yasak_norm: set[str]) -> list[str]:
    """Val/test sorularıyla çakışan yardımcı cümleleri atar."""
    return [c for c in cumleler if normalize(c) not in yasak_norm]


# ---------- Ham kaynak okuyucular ----------

def load_turkqp(yol: Path) -> pd.DataFrame:
    d = pd.read_csv(yol)
    return d.rename(columns={"duplicate": "label"})[["q1", "q2", "label"]]


def load_tqp(yollar: list[Path]) -> pd.DataFrame:
    parcalar = [pd.read_csv(y) for y in yollar]
    d = pd.concat(parcalar, ignore_index=True).rename(columns={"input": "s1", "target": "s2"})
    return d.dropna().astype(str)


def load_leipzig(yol: Path, ad: str) -> list[str]:
    with tarfile.open(yol, "r:gz") as t:
        uye = t.getmember(f"{ad}/{ad}-sentences.txt")
        metin = t.extractfile(uye).read().decode("utf-8")
    return [satir.split("\t", 1)[1] for satir in metin.splitlines() if "\t" in satir]


def load_tapaco_tr(yol: Path) -> pd.DataFrame:
    with zipfile.ZipFile(yol) as z:
        metin = z.read("tapaco_v1.0/tr.txt").decode("utf-8")
    d = pd.read_csv(io.StringIO(metin), sep="\t", header=None, quoting=3,
                    names=["grup", "id", "cumle", "e1", "e2"], dtype=str)
    return d[["grup", "cumle"]].dropna()


# ---------- Hazırlama zinciri ----------

def load_kenet(yol: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """KeNet XML'inden tek kelimelik lemmaların synset'lerini ve zıt anlam synset çiftlerini okur."""
    import xml.etree.ElementTree as ET

    lemma, zit = [], set()
    kelime = None
    for _, el in ET.iterparse(str(yol), events=("end",)):
        if el.tag == "Lemma":
            kelime = turkish_lower(el.get("writtenForm", "").strip())
        elif el.tag == "Sense" and kelime and " " not in kelime:
            lemma.append((kelime, el.get("synset")))
        elif el.tag == "LexicalEntry":
            kelime = None
            el.clear()
        elif el.tag == "Synset":
            for r in el.findall("SynsetRelation"):
                if r.get("relType") == "antonym":
                    zit.add(tuple(sorted((el.get("id"), r.get("target")))))
            el.clear()
    return (pd.DataFrame(sorted(set(lemma)), columns=["lemma", "synset"]),
            pd.DataFrame(sorted(zit), columns=["synset_a", "synset_b"]))


def prepare_all(ham: Path, cikti: Path, seed: int = 42) -> dict:
    """Ham dosyalardan işlenmiş bölümleri ve yardımcı metinleri üretir."""
    cikti.mkdir(parents=True, exist_ok=True)
    istat: dict = {}
    temiz, sayac = clean_pairs(load_turkqp(ham / "TurkQP.csv"))
    istat["temizlik"] = sayac
    bol = group_split(temiz, seed=seed)
    for ad, d in bol.items():
        d[["q1", "q2", "label", "n1", "n2", "grup"]].to_csv(cikti / f"pairs_{ad}.tsv", sep="\t", index=False)
    istat["bolumler"] = {
        ad: {"cift": len(d), "pozitif": int(d["label"].sum()), "grup": int(d["grup"].nunique()),
             "soru": len(set(d["n1"]) | set(d["n2"]))}
        for ad, d in bol.items()
    }
    sizinti = leakage_table(bol)
    sizinti.to_csv(cikti / "sizinti.tsv", sep="\t", index=False)
    istat["sizinti"] = sizinti.to_dict(orient="records")

    yasak = set(bol["val"]["n1"]) | set(bol["val"]["n2"]) | set(bol["test"]["n1"]) | set(bol["test"]["n2"])

    tqp = load_tqp([ham / "tqp_train.csv", ham / "tqp_dev.csv"])
    tqp["n1"] = tqp["s1"].map(normalize)
    tqp["n2"] = tqp["s2"].map(normalize)
    ham_tqp = len(tqp)
    tqp = tqp[(tqp["n1"] != tqp["n2"])]
    # TQP çiftleri iki yönlü yazılmış; yönsüz tekrar atılır.
    tqp["anahtar"] = [tuple(sorted(x)) for x in zip(tqp["n1"], tqp["n2"])]
    tqp = tqp.drop_duplicates(subset=["anahtar"]).drop(columns=["anahtar"])
    temiz_tqp = len(tqp)
    cakisan = tqp["n1"].isin(yasak) | tqp["n2"].isin(yasak)
    tqp = tqp[~cakisan]
    tqp[["s1", "s2", "n1", "n2"]].to_csv(cikti / "tqp_pairs.tsv", sep="\t", index=False)
    istat["tqp"] = {"ham": ham_tqp, "temiz": temiz_tqp, "valtest_cakisan": int(cakisan.sum()), "kalan": len(tqp),
                    "benzersiz_cumle": len(set(tqp["n1"]) | set(tqp["n2"]))}

    istat["leipzig"] = {}
    for kisa, ad in LEIPZIG.items():
        dosya = next(k["dosya"] for k in KAYNAKLAR if k["ad"] == f"leipzig_{kisa}")
        cumleler = load_leipzig(ham / dosya, ad)
        kalan = filter_aux_sentences(cumleler, yasak)
        (cikti / f"leipzig_{kisa}.txt").write_text("\n".join(kalan), encoding="utf-8")
        istat["leipzig"][kisa] = {"cumle": len(cumleler), "kalan": len(kalan),
                                  "kelime": sum(len(words(c)) for c in kalan)}

    tapaco = load_tapaco_tr(ham / "tapaco_v1.0.zip")
    tapaco["n"] = tapaco["cumle"].map(normalize)
    ham_tap = len(tapaco)
    tapaco = tapaco[~tapaco["n"].isin(yasak)]
    tapaco[["grup", "cumle", "n"]].to_csv(cikti / "tapaco_tr.tsv", sep="\t", index=False)
    istat["tapaco"] = {"cumle": ham_tap, "kalan": len(tapaco), "grup": int(tapaco["grup"].nunique()),
                       "soru_cumlesi": int(tapaco["cumle"].str.strip().str.endswith("?").sum())}

    if (ham / "kenet.xml").exists():
        lemma, zit = load_kenet(ham / "kenet.xml")
        lemma.to_csv(cikti / "kenet_lemma.tsv", sep="	", index=False)
        zit.to_csv(cikti / "kenet_zit.tsv", sep="	", index=False)
        istat["kenet"] = {"lemma": int(lemma["lemma"].nunique()), "synset": int(lemma["synset"].nunique()),
                          "zit_cift": len(zit)}
    return istat


def load_split(proc: Path, ad: str) -> pd.DataFrame:
    """İşlenmiş bir bölümü okur."""
    return pd.read_csv(proc / f"pairs_{ad}.tsv", sep="\t", dtype={"q1": str, "q2": str, "n1": str, "n2": str},
                       keep_default_na=False)


def pair_overlap_counts(df: pd.DataFrame) -> Counter:
    """Çiftlerin ortak kelime sayısı dağılımı."""
    return Counter(len(set(a.split()) & set(b.split())) for a, b in zip(df["n1"], df["n2"]))


def group_sizes(df: pd.DataFrame) -> dict:
    out = defaultdict(int)
    for g in df["grup"]:
        out[g] += 1
    return dict(out)
