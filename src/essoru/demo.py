"""Gradio demosu: iki sorunun karşılaştırılması, benzer soru arama, kelimenin BPE parçaları, kökü ve komşuları.

Çalıştırma: python -m essoru.demo
"""

import numpy as np

from essoru.features import content_words, strip_politeness
from essoru.predictor import load_predictor
from essoru.stemmer import stem
from essoru.text import normalize, words

_PU = None


def _pu():
    global _PU
    if _PU is None:
        _PU = load_predictor()
    return _PU


def on_eleme(sorgu: str, havuz: list[str], n: int = 200) -> list[str]:
    """Ortak içerik kelimesi ya da kökü en çok olan n aday; model yalnızca bunları puanlar."""
    a = content_words(sorgu)
    ka = {stem(w) for w in a}

    def ortak(q):
        b = content_words(q)
        return (len(a & b), len(ka & {stem(w) for w in b}))

    return sorted(havuz, key=lambda q: (-ortak(q)[0], -ortak(q)[1], q))[:n]


def benzer_sorular(sorgu: str, havuz: list[str], pu, n: int = 10) -> list[tuple[str, float, str]]:
    """Havuzdaki sorular 'aynı' olasılığına göre sıralanır; sorgunun kendisi atlanır."""
    ns = normalize(sorgu)
    adaylar = [q for q in on_eleme(sorgu, havuz) if normalize(q) != ns]
    if not adaylar:
        return []
    p = pu.score([(sorgu, q) for q in adaylar])
    sira = sorted(range(len(adaylar)), key=lambda i: (-p[i], adaylar[i]))[:n]
    return [(adaylar[i], float(p[i]), "aynı" if p[i] > pu.esik else "farklı") for i in sira]


_HAVUZ = None


def _havuz() -> list[str]:
    """Train çiftlerindeki farklı sorular (val ve test soruları demoda aranmaz)."""
    global _HAVUZ
    if _HAVUZ is None:
        from essoru.corpus import pairs
        from essoru.paths import PROC

        _HAVUZ = sorted({q for c in pairs(PROC, "train") for q in (c["q1"], c["q2"])})
    return _HAVUZ


def soru_ara(sorgu: str) -> str:
    if not sorgu.strip():
        return "Bir soru girilmeli."
    out = benzer_sorular(sorgu, _havuz(), _pu())
    satir = ["| # | Soru | 'aynı' olasılığı | Karar |", "|---|---|---|---|"]
    satir += [f"| {i + 1} | {q} | {f'{p:.3f}'.replace('.', ',')} | {k} |" for i, (q, p, k) in enumerate(out)]
    return (f"Havuz: train soruları ({len(_havuz())}). Ortak kelime ya da köke göre ön elenen en çok 200 aday "
            f"modelle puanlandı. Eşik ({f'{_pu().esik:.3f}'.replace('.', ',')}) val doğruluğuna göre seçildi ve "
            "cömerttir: model yanlış 'aynı'ya yatkın (bkz. reports/hata_analizi.md); sıralama karardan daha "
            "anlamlıdır.\n\n" + "\n".join(satir))


def kelime_incele(kelime: str) -> tuple[str, str]:
    """BPE parçaları, kök ve en yakın 10 kelime; vektörü yoksa 'yok'."""
    pu = _pu()
    w = words(kelime)
    if not w:
        return "yok", "yok"
    k = w[0]
    bpe = pu.kaynak.bpe
    emb = pu.kaynak.emb
    parcalar = " | ".join(p.replace("</w>", "·") for p in bpe.encode_word(k)) + f"   (kök: {stem(k, set(emb.w2i))})"
    if emb.word_vector(k) is None:
        return parcalar, "yok"
    durum = "sözlükte" if k in emb.w2i else "sözlük dışı (yalnızca alt parçalardan)"
    satir = [f"{i + 1}) {x} — {c:.3f}".replace(".", ",") for i, (x, c) in enumerate(emb.most_similar(k, 10))]
    return parcalar, f"[{durum}]\n" + "\n".join(satir)


def aciklama(q1: str, q2: str) -> dict:
    """Puan, karar ve gerekçe: farklı içerik kelimeleri ve puanı en çok düşüren özellikler."""
    pu = _pu()
    p = float(pu.score([(q1, q2)])[0])
    ham = float(pu.raw_score([(q1, q2)])[0])
    f = pu.f
    x = f.features(q1, q2)
    if pu.sutun is not None:
        x = x[pu.sutun]
    isim = [f.names[i] for i in (pu.sutun if pu.sutun is not None else range(len(f.names)))]
    z = pu.std.transform(x[None, :])
    # Her özelliği train ortalamasına çekince puan ne kadar değişiyor.
    etki = []
    for i, ad in enumerate(isim):
        if ad.startswith(("fark_", "carpim_")) and ad[-1].isdigit():
            continue
        z2 = z.copy()
        z2[0, i] = 0.0
        p2 = float(np.min([pl.predict(m.predict_logit(z2)) for m, pl in zip(pu.modeller, pu.plattlar)]))
        etki.append((ad, ham - p2, float(x[i])))
    etki.sort(key=lambda t: t[1])
    a, b = content_words(q1), content_words(q2)
    uyari = []
    for q in (q1, q2):
        n = len(strip_politeness(q).split())
        if n <= 2:
            uyari.append(f"Uyarı: '{q}' çok kısa ({n} kelime); kısaltma sorunu çözülmedi, karar güvenilir değil.")
    if ham > p + 1e-9:
        uyari.append("Not: model puanı, soruların kendileriyle aldığı puanla sınırlandı (puan tavanı).")
    return {"puan": p, "karar": "aynı" if p > pu.esik else "farklı", "esik": pu.esik,
            "yalniz_a": sorted(a - b), "yalniz_b": sorted(b - a), "ortak": sorted(a & b),
            "dusurenler": [t for t in etki if t[1] < 0][:4], "artiranlar": [t for t in etki[::-1] if t[1] > 0][:4],
            "uyari": uyari}


def soru_karsilastir(q1: str, q2: str) -> str:
    if not q1.strip() or not q2.strip():
        return "İki soru da girilmeli."
    r = aciklama(q1, q2)

    def v(x):
        return f"{x:.3f}".replace(".", ",")

    s = [f"**Karar: {r['karar']}** — 'aynı' olasılığı {v(r['puan'])} (eşik {v(r['esik'])})", ""]
    s += [f"- Yalnızca A'da: {', '.join(r['yalniz_a']) or '—'}",
          f"- Yalnızca B'de: {', '.join(r['yalniz_b']) or '—'}",
          f"- Ortak içerik: {', '.join(r['ortak']) or '—'}", "", "Puanı en çok düşüren özellikler:"]
    s += [f"- {ad} (değer {v(x)}): {v(d)}" for ad, d, x in r["dusurenler"]] or ["- —"]
    s += ["", "Puanı en çok artıran özellikler:"]
    s += [f"- {ad} (değer {v(x)}): +{v(d)}" for ad, d, x in r["artiranlar"]] or ["- —"]
    if r["uyari"]:
        s += [""] + [f"> {u}" for u in r["uyari"]]
    return "\n".join(s)


def arayuz():
    import gradio as gr

    with gr.Blocks(title="EşSoru") as demo:
        gr.Markdown("# EşSoru\nTürkçe soru eşleştirme; BPE ve embedding sıfırdan NumPy ile yazıldı.")
        with gr.Tab("Soru çifti"):
            a = gr.Textbox(label="Soru A", value="Burs ne zaman verilecek?")
            b = gr.Textbox(label="Soru B", value="Burslar hangi tarihte veriliyor?")
            out = gr.Markdown()
            gr.Button("Karşılaştır").click(soru_karsilastir, [a, b], out)
            gr.Examples([["Burs ne zaman verilecek?", "Burs kimlere verilecek?"],
                         ["Aldığım burs kaç yıl için geçerli?", "Okulun verdiği burslar kaç yıl geçerli?"],
                         ["Kütüphane ne zaman açılacak?", "Kütüphane ne zaman kapanacak?"],
                         ["burs", "Burs başvurusu nereye yapılır?"]], [a, b])
        with gr.Tab("Benzer soru ara"):
            sq = gr.Textbox(label="Soru", value="Burs ne zaman yatırılır?")
            so = gr.Markdown()
            gr.Button("Ara").click(soru_ara, sq, so)
        with gr.Tab("Kelime"):
            k = gr.Textbox(label="Kelime", value="burslarımızdan")
            p = gr.Textbox(label="BPE parçaları (· kelime sonu) ve kök")
            n = gr.Textbox(label="En yakın kelimeler", lines=11)
            gr.Button("İncele").click(kelime_incele, k, [p, n])
    return demo


if __name__ == "__main__":
    arayuz().launch()
