"""Gradio demosu: kelimenin BPE parçaları ve en yakın kelimeleri, iki sorunun karşılaştırılması.

Çalıştırma: python -m essoru.demo
"""

import numpy as np

from essoru.features import content_words, strip_politeness
from essoru.predictor import load_predictor
from essoru.text import words

_PU = None


def _pu():
    global _PU
    if _PU is None:
        _PU = load_predictor()
    return _PU


def kelime_incele(kelime: str) -> tuple[str, str]:
    """BPE parçaları ve en yakın 10 kelime; vektörü yoksa 'yok'."""
    pu = _pu()
    w = words(kelime)
    if not w:
        return "yok", "yok"
    k = w[0]
    bpe = pu.kaynak.bpe
    parcalar = " | ".join(p.replace("</w>", "·") for p in bpe.encode_word(k))
    emb = pu.kaynak.emb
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
        with gr.Tab("Kelime"):
            k = gr.Textbox(label="Kelime", value="burslarımızdan")
            p = gr.Textbox(label="BPE parçaları (· kelime sonu)")
            n = gr.Textbox(label="En yakın kelimeler", lines=11)
            gr.Button("İncele").click(kelime_incele, k, [p, n])
    return demo


if __name__ == "__main__":
    arayuz().launch()
