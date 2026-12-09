"""Ham veriyi temizler, grup bazlı böler ve veri istatistikleri raporunu yazar."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from essoru.data import KAYNAKLAR, load_split, pair_overlap_counts, prepare_all  # noqa: E402
from essoru.paths import PROC, RAW, REPORTS, SEED  # noqa: E402
from essoru.report import fmt, md_table  # noqa: E402


def rapor_yaz(istat: dict) -> str:
    t = istat["temizlik"]
    s = ["# Veri istatistikleri", "",
         "Bu rapor `scripts/prepare_data.py` tarafından üretilir; bütün sayılar ölçülmüştür.", "",
         "## Kaynaklar", "",
         md_table(["Kaynak", "Dosya", "SHA-256 (ilk 12)", "Lisans"],
                  [[k["ad"], k["dosya"], k["sha256"][:12], k["lisans"]] for k in KAYNAKLAR]), "",
         "## TurkQP temizliği", "",
         md_table(["Adım", "Çift"], [
             ["ham", t["ham"]], ["kendisiyle eşlenen (atıldı)", t["kendisiyle"]],
             ["çelişkili anahtar sayısı", t["celiski_cift"]], ["çelişkili satır (atıldı)", t["celiski_satir"]],
             ["tekrar (atıldı)", t["tekrar"]], ["temiz", t["temiz"]]]), "",
         f"## Grup bazlı ayırma (seed {SEED}, hedef 80/10/10)", "",
         "Çiftlerle bağlı sorular (a–b, b–c) tek grup sayılır ve grup bütün olarak bir bölüme gider.", ""]
    toplam = sum(b["cift"] for b in istat["bolumler"].values())
    s.append(md_table(["Bölüm", "Çift", "Oran", "Pozitif", "Pozitif oranı", "Grup", "Soru"], [
        [ad, b["cift"], fmt(b["cift"] / toplam), b["pozitif"], fmt(b["pozitif"] / b["cift"]), b["grup"], b["soru"]]
        for ad, b in istat["bolumler"].items()]))
    s += ["", "## Sızıntı denetimi", "",
          "Yakın kopya: kelime Jaccard benzerliği 0,8 ve üstü olan başka bölümdeki soru.", "",
          md_table(["Bölümler", "Ortak soru", "Ortak çift", "Yakın kopya soru"],
                   [[r["bolumler"], r["ortak_soru"], r["ortak_cift"], r["yakin_kopya_soru"]] for r in istat["sizinti"]]),
          "", "## Örtüşme dağılımı (ortak kelime sayısı, train)", ""]
    tr = load_split(PROC, "train")
    satir = []
    for etiket in (1, 0):
        c = pair_overlap_counts(tr[tr["label"] == etiket])
        n = sum(c.values())
        satir.append([f"etiket {etiket}"] + [fmt(c.get(k, 0) / n) for k in range(5)] + [fmt(sum(v for k, v in c.items() if k >= 5) / n)])
    s.append(md_table(["", "0", "1", "2", "3", "4", "5+"], satir))
    q = istat["tqp"]
    s += ["", "## TQP", "",
          md_table(["Adım", "Sayı"], [["ham çift (train+dev)", q["ham"]], ["temiz çift", q["temiz"]],
                                     ["val/test sorusuyla çakışan (atıldı)", q["valtest_cakisan"]],
                                     ["kalan çift", q["kalan"]], ["benzersiz cümle", q["benzersiz_cumle"]]]),
          "", "TQP etiketli eğitim verisi olarak kullanılmaz; ham metin ve eş anlamlı ifade kaynağıdır.",
          "", "## Ek ham metin", ""]
    rows = [[f"Leipzig {k}", v["cumle"], v["kalan"], v["kelime"]] for k, v in istat["leipzig"].items()]
    tp = istat["tapaco"]
    rows.append(["TaPaCo tr", tp["cumle"], tp["kalan"], "–"])
    s.append(md_table(["Kaynak", "Cümle", "Val/test süzgecinden sonra", "Kelime"], rows))
    s += ["", f"TaPaCo tr: {fmt(tp['grup'])} eş anlamlı grup, {fmt(tp['soru_cumlesi'])} soru cümlesi. "
          "TQP, TaPaCo'nun soru işaretiyle biten gruplarından türetilmiştir.", ""]
    if "kenet" in istat:
        k = istat["kenet"]
        s += ["## KeNet", "",
              f"Tek kelimelik {fmt(k['lemma'])} lemma, {fmt(k['synset'])} synset, {fmt(k['zit_cift'])} zıt anlamlı "
              "synset çifti. Yalnızca yerelde, eş/zıt anlam özellikleri için kullanılır (GPL-3.0, dağıtılmaz).", ""]
    return "\n".join(s)


def main() -> int:
    istat = prepare_all(RAW, PROC, seed=SEED)
    (PROC / "istatistik.json").write_text(json.dumps(istat, ensure_ascii=False, indent=1), encoding="utf-8")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "veri.md").write_text(rapor_yaz(istat), encoding="utf-8", newline="\n")
    print(json.dumps(istat["bolumler"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    pd.options.mode.chained_assignment = None
    sys.exit(main())
