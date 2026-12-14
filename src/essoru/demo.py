"""Gradio demosu: iki soruyu adım adım karşılaştırma, benzer soru arama ve kelime inceleme.

Çalıştırma: python -m essoru.demo [--share]

Görünüm essoru-demo projesindeki tasarımdan alındı (logo, renkler, beş adımlı açıklama); hesapların hepsi bu
projenin seçilen modeliyle yapılır. explain, render_html, reasons ve commentary arayüzden bağımsızdır ve test edilir.
"""

import argparse
import base64
import re
from html import escape
from pathlib import Path

import numpy as np

from essoru.extras import sayi_degerleri
from essoru.features import content_words, has_negation, strip_politeness
from essoru.predictor import load_predictor
from essoru.qtype import question_types
from essoru.stemmer import stem
from essoru.text import normalize, words

LOGO_FILE = Path(__file__).resolve().parent / "assets" / "logo.webp"

# Logodaki iki renk.
NAVY, BLUE = "#0a3296", "#009edf"

# Hazır örnekler: ilk beşi aynı, son beşi farklı anlamda; seçilen model hepsinde doğru tarafta puan veriyor.
EXAMPLES = [
    ["Burs için nereye başvurmalıyım?", "Burs başvurusu nereye yapılır?"],
    ["Ders kaydımı yapamadım ne yapmalıyım?", "Belirlenen tarihlerde ders kaydı yapamadım, ne yapmam gerekiyor?"],
    ["Staj sigortası hakkında bilgi alabilir miyim?", "Staj sigortası ile ilgili bilgi almak istiyorum"],
    ["Kütüphane hafta sonu açık mı?", "Kütüphane cumartesi ve pazar günleri açık mı?"],
    ["Erasmus başvuruları ne zaman başlıyor?", "Erasmus için başvuru tarihleri ne zaman?"],
    ["Burs başvurusu nereye yapılır?", "Burs başvurusu ne zaman yapılır?"],
    ["Aldığım burs kaç yıl geçerli?", "Hangi durumlarda bursum kesilir?"],
    ["Staj zorunlu mu?", "Staj kaç gün sürüyor?"],
    ["Mezuniyet töreni ne zaman yapılacak?", "Mezun olmak için kaç kredi gerekiyor?"],
    ["Yurt ücretleri ne kadar?", "Kütüphane saat kaçta kapanıyor?"],
]

TYPE_NAMES = {"zaman": "ne zaman", "yer": "nerede / nereye", "kim": "kim", "neden": "neden", "nasil": "nasıl",
              "miktar": "ne kadar / kaç", "hangi": "hangi", "ne": "ne / nedir", "mi": "evet-hayır (… mı?)"}

# Yorumda konu olarak gösterilmeyecek fiil çekimleri: başvurmalıyım, yapılır, yapamadım, başlayacak...
_VERBAL = re.compile(r"(yor\w{0,4}|[ae]c[ae]k\w{0,3}|m[ae]l[ıi]\w{0,4}|[ae]bil\w{0,6}|[ıiuü]l[ıiuü]r|[ıiuü]n[ıiuü]r"
                     r"|[ae]m[ae]d[ıi]\w{0,3}|d[ıiuü]m|t[ıiuü]m|m[ae]k|m[ıiuü]ş\w{0,3})$")

_PU = None


def _pu():
    global _PU
    if _PU is None:
        _PU = load_predictor()
    return _PU


def logo_data_uri() -> str:
    """Logoyu sayfaya gömmek için base64 veri adresi; Colab'da ayrı dosya sunmak gerekmez."""
    return "data:image/webp;base64," + base64.b64encode(LOGO_FILE.read_bytes()).decode("ascii")


def to_score(x: float) -> int:
    """Benzerliği 0-100 arası tam sayıya çevirir."""
    return int(round(min(max(float(x), 0.0), 1.0) * 100))


# ---------- hesaplar ----------

def _icerik_sirali(q: str) -> list[str]:
    """İçerik kelimeleri, sorudaki sırasıyla."""
    c = content_words(q)
    out = []
    for w in strip_politeness(q).split():
        if w in c and w not in out:
            out.append(w)
    return out


def _birim(v) -> np.ndarray | None:
    if v is None:
        return None
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def _hizalama(d1: list[str], d2: list[str], emb) -> float:
    """Farklı kelimelerin birbirine en yakın eşlerinin ortalama kosinüsü (iki yönlü)."""
    v1 = [x for x in (_birim(emb.word_vector(w)) for w in d1) if x is not None]
    v2 = [x for x in (_birim(emb.word_vector(w)) for w in d2) if x is not None]
    if not v1 or not v2:
        return 0.0
    S = np.stack(v1) @ np.stack(v2).T
    return float((S.max(1).mean() + S.max(0).mean()) / 2)


def explain(q1: str, q2: str, pu=None) -> dict:
    """Ekranda gösterilen her şey: parçalar, vektörler, 0-100 puanlar ve kararın gerekçeleri."""
    pu = pu or _pu()
    k = pu.kaynak
    sozluk = set(k.emb.w2i)

    def kelimeler(q):
        out = []
        for w in words(q):
            v = k.emb.word_vector(w)
            adimlar = []
            for a in k.bpe.merge_steps(w):
                g = [p.replace("</w>", "") for p in a if p != "</w>"]
                if not adimlar or g != adimlar[-1]:
                    adimlar.append(g)
            out.append({"word": w, "pieces": adimlar[-1], "steps": adimlar,
                        "vector": [float(x) for x in (v[:4] if v is not None else np.zeros(4))]})
        return out

    a, b = _icerik_sirali(q1), _icerik_sirali(q2)
    ka, kb = {stem(w, sozluk) for w in a}, {stem(w, sozluk) for w in b}
    d1 = [w for w in a if stem(w, sozluk) not in kb]
    d2 = [w for w in b if stem(w, sozluk) not in ka]
    p = float(pu.score([(q1, q2)])[0])
    ham = float(pu.raw_score([(q1, q2)])[0])
    n1, n2 = sayi_degerleri(q1), sayi_degerleri(q2)
    return {
        "q1": q1, "q2": q2,
        "words1": kelimeler(q1), "words2": kelimeler(q2),
        "vector1": [float(x) for x in k.encoder.encode(q1)], "vector2": [float(x) for x in k.encoder.encode(q2)],
        "piece_score": to_score(k.tf_bpe.cosine(q1, q2)),
        "vector_score": to_score(k.encoder.cosine(q1, q2)),
        "align_score": to_score(_hizalama(d1, d2, k.emb)),
        "meaning_score": to_score(p), "threshold_score": to_score(pu.esik),
        "same": p > pu.esik,
        "short": min(len(strip_politeness(q1).split()), len(strip_politeness(q2).split())) < 2,
        "tavan": ham > p + 1e-9,
        "types1": sorted(question_types(q1)), "types2": sorted(question_types(q2)),
        "diff1": d1, "diff2": d2,
        "numbers1": [str(x) for x in sorted(n1)], "numbers2": [str(x) for x in sorted(n2)],
        "number_mismatch": n1 != n2,
        "negation_mismatch": has_negation(q1) != has_negation(q2),
        "shared": [w for w in a if stem(w, sozluk) in kb and not _VERBAL.search(w)],
    }


# ---------- çizim ----------

CSS = """
footer, .show-api, .built-with {display: none !important;}
.gradio-container {max-width: 980px !important; margin: 0 auto !important;}
#baslik {text-align: center; padding: 24px 0 8px;}
#baslik img {width: 96px; height: 96px; display: block; margin: 0 auto 10px;}
#baslik h1 {font-size: 2.5rem; font-weight: 800; letter-spacing: -.5px; margin: 0;
  background: linear-gradient(90deg, #0a3296, #009edf);
  -webkit-background-clip: text; background-clip: text; color: transparent;}
#baslik p {margin: 6px auto 0; opacity: .75; font-size: 1.05rem; max-width: 640px;}
.es {font-size: 15px; line-height: 1.55;}
.es .kart {border: 1px solid var(--border-color-primary); border-radius: 16px; padding: 18px 20px; margin: 14px 0;
  background: var(--block-background-fill); box-shadow: 0 1px 3px rgba(0,0,0,.06);}
.es .adim {display: flex; align-items: center; gap: 10px; margin-bottom: 4px;}
.es .no {width: 28px; height: 28px; border-radius: 50%; background: linear-gradient(135deg, #0a3296, #009edf);
  color: #fff; font-weight: 700; display: flex; align-items: center; justify-content: center; flex: none;}
.es h3 {margin: 0; font-size: 1.1rem;}
.es .aciklama {opacity: .72; margin: 2px 0 12px;}
.es .soru {font-weight: 600; margin: 14px 0 8px; opacity: .85;}
.es .merdivenler {display: flex; flex-wrap: wrap; gap: 10px;}
.es .merdiven {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 8px 10px;
  background: rgba(127,127,127,.04);}
.es .basamak {display: flex; flex-wrap: nowrap; gap: 3px; margin: 3px 0;}
.es .basamak.son .parca {background: #0a3296; color: #fff;}
.es .parca {display: inline-block; padding: 1px 6px; border-radius: 5px; font-family: var(--font-mono); font-size: 13.5px;
  background: rgba(0,158,223,.15);}
.es .ok {font-size: 11px; opacity: .45; text-align: center; line-height: 1;}
.es .tablo {overflow-x: auto;}
.es table.vektor {border-collapse: collapse; width: 100%; font-size: 14px;}
.es table.vektor th, .es table.vektor td {padding: 6px 8px; border-bottom: 1px solid var(--border-color-primary);
  text-align: right; white-space: nowrap;}
.es table.vektor th:first-child, .es table.vektor td:first-child,
.es table.vektor th:nth-child(2), .es table.vektor td:nth-child(2) {text-align: left;}
.es table.vektor td.sayi {font-family: var(--font-mono);}
.es table.vektor tr.toplam td {font-weight: 700; border-bottom: 0; background: rgba(0,158,223,.10);}
.es .olcumler {display: grid; grid-template-columns: 1fr 1fr; gap: 14px;}
.es .olcum {border-radius: 12px; padding: 14px; background: rgba(127,127,127,.06);}
.es .olcum .ad {font-weight: 600;}
.es .olcum .deger {font-size: 1.9rem; font-weight: 700;}
.es .cubuk {height: 8px; border-radius: 4px; background: rgba(127,127,127,.18); overflow: hidden; margin: 4px 0 8px;}
.es .cubuk i {display: block; height: 100%; background: linear-gradient(90deg, #0a3296, #009edf);}
.es .yorum {border-left: 4px solid #009edf; background: rgba(0,158,223,.08); padding: 12px 14px; border-radius: 10px;
  margin: 0;}
.es .olcum p {margin: 0; font-size: 13.5px; opacity: .75;}
.es .sonuc {display: flex; align-items: center; gap: 22px; flex-wrap: wrap;}
.es .halka {width: 140px; height: 140px; border-radius: 50%; display: flex; align-items: center;
  justify-content: center; flex: none;}
.es .halka div {width: 112px; height: 112px; border-radius: 50%; background: var(--block-background-fill);
  display: flex; align-items: center; justify-content: center; font-size: 2rem; font-weight: 800;}
.es .karar {font-size: 1.25rem; font-weight: 700;}
.es .karar small {display: block; font-size: .9rem; font-weight: 400; opacity: .7;}
.es .uyari {border-left: 4px solid #f59e0b; background: rgba(245,158,11,.12); padding: 10px 12px;
  border-radius: 8px; margin: 12px 0 0;}
.es ul.nedenler {list-style: none; padding: 0; margin: 10px 0 0;}
.es ul.nedenler li {display: flex; gap: 10px; padding: 8px 0; border-top: 1px solid var(--border-color-primary);}
.es ul.nedenler li:first-child {border-top: 0;}
.es .ikon {width: 22px; height: 22px; border-radius: 50%; flex: none; display: flex; align-items: center;
  justify-content: center; font-size: 13px; font-weight: 700; color: #fff;}
.es .ikon.iyi {background: #16a34a;} .es .ikon.kotu {background: #dc2626;} .es .ikon.bilgi {background: #64748b;}
.es table.liste {border-collapse: collapse; width: 100%;}
.es table.liste th, .es table.liste td {padding: 8px; border-bottom: 1px solid var(--border-color-primary); text-align: left;}
.es table.liste td.sayi {text-align: right; font-family: var(--font-mono); white-space: nowrap;}
@media (max-width: 640px) {.es .olcumler {grid-template-columns: 1fr;}}
"""


def _types(types: list[str]) -> str:
    return " ve ".join(f"<b>{TYPE_NAMES.get(t, t)}</b>" for t in types)


def _words(ws: list[str]) -> str:
    return ", ".join(f"<b>{escape(w)}</b>" for w in ws)


def _number(x: float) -> str:
    """Sayıyı Türkçe ondalık virgülle ve işaretiyle yazar: 0.123 -> +0,12."""
    return f"{x:+.2f}".replace(".", ",").replace("-", "−")


def reasons(r: dict) -> list[tuple[str, str]]:
    """Puanı etkileyen işaretler: (iyi | kotu | bilgi, metin)."""
    out = []
    t1, t2 = r["types1"], r["types2"]
    if t1 and t2 and set(t1) & set(t2):
        out.append(("iyi", f"Soru türü aynı: ikisi de {_types(sorted(set(t1) & set(t2)))} diye soruyor."))
    elif t1 and t2:
        out.append(("kotu", f"Soru türü farklı: 1. soru {_types(t1)}, 2. soru {_types(t2)} diye soruyor."))
    elif t1 or t2:
        which, types = ("2", t1) if t1 else ("1", t2)
        out.append(("bilgi", f"Soru türü karşılaştırılamadı: {which}. sorunun türü belirlenemedi "
                             f"(öbürü {_types(types)} diye soruyor)."))
    else:
        out.append(("bilgi", "Soru türü (ne zaman, nerede, nasıl…) iki soruda da belirlenemedi."))
    d1, d2 = r["diff1"], r["diff2"]
    if not d1 and not d2:
        out.append(("iyi", "Ekler ve selamlama dışında iki soru aynı kelimeleri kullanıyor."))
    elif not d1 or not d2:
        out.append(("kotu", f"Yalnız bir soruda fazladan içerik var: {_words(d1 or d2)}."))
    elif r["align_score"] >= 50:
        out.append(("iyi", f"Farklı kelimeler birbirine yakın: {_words(d1)} ↔ {_words(d2)} "
                           f"(yakınlık %{r['align_score']})."))
    else:
        out.append(("kotu", f"Farklı kelimeler birbirinden uzak: {_words(d1)} ↔ {_words(d2)} "
                            f"(yakınlık %{r['align_score']})."))
    if r["number_mismatch"]:
        out.append(("kotu", f"Sayılar farklı: {_words(r['numbers1']) or 'yok'} ↔ {_words(r['numbers2']) or 'yok'}."))
    if r["negation_mismatch"]:
        out.append(("kotu", "Sorulardan yalnız biri olumsuz (değil, yok, -me / -ma)."))
    out.append(("bilgi", f"Ortak parça benzerliği %{r['piece_score']}, kelime anlamı yakınlığı %{r['vector_score']}."))
    return out


def _ladder(word: dict) -> str:
    """Bir kelimenin harflerden son parçalara birleşme adımları; son satır vurgulanır."""
    rows = []
    for i, step in enumerate(word["steps"]):
        last = " son" if i == len(word["steps"]) - 1 else ""
        chips = "".join(f'<span class="parca">{escape(p)}</span>' for p in step)
        rows.append(f'<div class="basamak{last}">{chips}</div>')
    return '<div class="merdiven">' + '<div class="ok">↓</div>'.join(rows) + "</div>"


def _vector_table(ws: list[dict], question: list[float]) -> str:
    """Kelime vektörlerinin ve soru vektörünün ilk dört sayısı."""
    head = "<tr><th>Kelime</th><th>Parçalar</th>" + "".join(f"<th>{i}. sayı</th>" for i in range(1, 5)) + "<th></th></tr>"
    rows = [f"<tr><td>{escape(w['word'])}</td><td>{escape(' + '.join(w['pieces']))}</td>"
            + "".join(f'<td class="sayi">{_number(x)}</td>' for x in w["vector"]) + "<td>…</td></tr>" for w in ws]
    total = ('<tr class="toplam"><td>Soru</td><td>kelime vektörlerinin ağırlıklı ortalaması</td>'
             + "".join(f'<td class="sayi">{_number(x)}</td>' for x in question[:4]) + "<td>…</td></tr>")
    return f'<div class="tablo"><table class="vektor">{head}{"".join(rows)}{total}</table></div>'


def _measure(name: str, score: int, text: str) -> str:
    return (f'<div class="olcum"><div class="ad">{name}</div><div class="deger">%{score}</div>'
            f'<div class="cubuk"><i style="width:{score}%"></i></div><p>{text}</p></div>')


def _card(no: int, title: str, text: str, body: str) -> str:
    return (f'<div class="kart"><div class="adim"><span class="no">{no}</span><h3>{title}</h3></div>'
            f'<p class="aciklama">{text}</p>{body}</div>')


def render_html(r: dict) -> str:
    """explain() sonucunu beş adımlık bir sayfa olarak çizer. Kullanıcı girdisi kaçışlanır."""
    ladders = "".join(f'<div class="soru">{n}. soru</div><div class="merdivenler">'
                      + "".join(_ladder(w) for w in r[f"words{n}"]) + "</div>" for n in (1, 2))
    step1 = _card(1, "Parçalara ayırma (BPE)",
                  "Her kelime önce harflerine ayrılır. Sonra soru metinlerinde en sık yan yana gelen ikililer "
                  "adım adım birleştirilir; sistem bu birleştirmeleri eğitim sorularından kendisi öğrendi. Sık "
                  "kelimeler tek parçaya kadar birleşir, seyrek kelimeler kök ve eke benzer parçalarda kalır. "
                  "En alttaki satır kelimenin son hâli.", ladders)
    tables = "".join(f'<div class="soru">{n}. soru</div>' + _vector_table(r[f"words{n}"], r[f"vector{n}"])
                     for n in (1, 2))
    step2 = _card(2, "Sayılara çevirme (embedding)",
                  "Her kelimenin 100 sayıdan oluşan bir vektörü var; tabloda ilk dördü görünüyor. Bu sayılar "
                  "kelimelerin hangi kelimelerle birlikte geçtiğinden öğrenildi: benzer yerlerde kullanılan "
                  "kelimelerin sayıları birbirine benzer. Sözlükte olmayan bir kelimenin vektörü harf "
                  "parçalarından kurulur. Sorunun vektörü, nadir kelimelere daha çok ağırlık veren ortalamadır "
                  "(her soruda ortak olan yön çıkarılarak).", tables)
    step3 = _card(3, "Benzerlik ölçümleri", "İki basit ölçü: %100 tamamen aynı, %0 hiç benzerlik yok.",
                  '<div class="olcumler">'
                  + _measure("Ortak parça benzerliği", r["piece_score"],
                             "İki soru aynı BPE parçalarını ne kadar paylaşıyor? Nadir parçalar daha çok sayılır.")
                  + _measure("Kelime anlamı yakınlığı", r["vector_score"],
                             "İki sorunun vektörü ne kadar aynı yöne bakıyor? Farklı ama yakın anlamlı kelimeler "
                             "de benzer sayılır.")
                  + "</div>")
    ring = (f'<div class="halka" style="background:conic-gradient({NAVY}, {BLUE} {r["meaning_score"]}%, '
            f'rgba(127,127,127,.18) 0)"><div>%{r["meaning_score"]}</div></div>')
    karar = ("Aynı soru" if r["same"] else "Farklı sorular")
    karar_html = (f'<div class="karar">{karar}<small>Karar sınırı %{r["threshold_score"]}: bu değerin üstü '
                  f'"aynı" sayılır.</small></div>')
    warning = ('<div class="uyari">Sorulardan biri tek kelime. Sistem kısaltılmış bir soruyu tam sorudan iyi '
               'ayıramıyor; bu sonuca güvenmeyin.</div>') if r["short"] else ""
    if r.get("tavan"):
        warning += ('<div class="uyari">Puan, soruların her birinin kendisiyle aldığı puanla sınırlandı: bir çift, '
                    'bir sorunun kendisiyle eşleşmesinden daha "aynı" olamaz.</div>')
    items = "".join(f'<li><span class="ikon {k}">{"✓" if k == "iyi" else "✗" if k == "kotu" else "i"}</span>'
                    f"<span>{t}</span></li>" for k, t in reasons(r))
    step4 = _card(4, "Anlam benzerliği",
                  "İki sorunun aynı şeyi sorma olasılığı. Model yukarıdaki ölçümleri ve aşağıdaki işaretleri "
                  "birlikte değerlendirir.",
                  f'<div class="sonuc">{ring}{karar_html}</div>{warning}'
                  f'<h3 style="margin-top:16px">Neye göre puanlandı?</h3><ul class="nedenler">{items}</ul>')
    step5 = _card(5, "Yorum", "Üç ölçünün birlikte söylediği.", f'<p class="yorum">{commentary(r)}</p>')
    return f'<div class="es">{step1}{step2}{step3}{step4}{step5}</div>'


def commentary(r: dict) -> str:
    """Ortak parça, kelime anlamı ve anlam benzerliğini birlikte yorumlayan kısa metin."""
    p, v, m, t = r["piece_score"], r["vector_score"], r["meaning_score"], r["threshold_score"]
    topic = (f"İki soru da {_words(r['shared'][:1])} ile ilgili. " if r["shared"]
             else "Sorular ortak bir konu kelimesi paylaşmıyor. ")
    similar = f"kelimeler benzese de (%{p} / %{v}) " if p >= 40 or v >= 60 else ""
    t1, t2 = r["types1"], r["types2"]
    if r["same"]:
        if p >= 50:
            body = (f"Kelimelerin çoğu ortak (%{p}) ve anlamları da yakın (%{v}); model iki sorunun aynı bilgiyi "
                    f"istediğini düşünüyor (%{m}).")
        else:
            body = (f"Sorular farklı kelimelerle yazılmış (ortak parça %{p}), ama kelimelerin anlamı yakın (%{v}); "
                    f"model ikisinin aynı bilgiyi istediği sonucuna varıyor (%{m}).")
    elif not r["shared"] and p < 30 and v < 50:
        body = f"Hem kelimeler (%{p}) hem anlamlar (%{v}) birbirinden uzak; model bunları farklı sorular sayıyor (%{m})."
    elif t1 and t2 and not set(t1) & set(t2):
        body = (f"Ama 1. soru {_types(t1)}, 2. soru {_types(t2)} diye soruyor; {similar}"
                f"model farklı bilgiler istendiğini düşünüyor (%{m}).")
    elif r["diff1"] and r["diff2"] and r["align_score"] < 50:
        body = (f"Ama {_words(r['diff1'][:3])} ile {_words(r['diff2'][:3])} birbirinden uzak; model sorunun "
                f"konusunun ya da istenen bilginin değiştiğini düşünüyor (%{m}).")
    elif bool(r["diff1"]) != bool(r["diff2"]):
        body = (f"Ama bir soruda fazladan {_words((r['diff1'] or r['diff2'])[:3])} var; model bunun soruyu "
                f"değiştirdiğini düşünüyor (%{m}).")
    else:
        body = f"Ortak kelimeler olsa da (%{p} / %{v}) model iki sorunun farklı şeyler sorduğunu düşünüyor (%{m})."
    edge = " Ancak puan sınıra yakın; bu sonuç kesin değil." if abs(m - t) < 8 else ""
    if r.get("short"):
        edge += " Sorulardan biri tek kelime olduğu için bu yoruma güvenmeyin."
    return topic + body + edge


# ---------- benzer soru arama ve kelime ----------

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


def soru_ara_html(sorgu: str) -> str:
    if not sorgu.strip():
        return '<div class="es"><div class="kart">Bir soru yazın.</div></div>'
    pu = _pu()
    out = benzer_sorular(sorgu, _havuz(), pu)
    satir = "".join(f"<tr><td>{i + 1}</td><td>{escape(q)}</td><td class='sayi'>%{to_score(p)}</td><td>{k}</td></tr>"
                    for i, (q, p, k) in enumerate(out))
    return ('<div class="es"><div class="kart">'
            f'<p class="aciklama">Eğitim soruları ({len(_havuz())}) içinde ortak kelime ya da köke göre ön elenen en '
            f'çok 200 aday modelle puanlandı. Karar sınırı %{to_score(pu.esik)}; model "aynı" demeye yatkın '
            'olduğu için sıralama karardan daha anlamlıdır.</p>'
            '<table class="liste"><tr><th>#</th><th>Soru</th><th>Benzerlik</th><th>Karar</th></tr>'
            f"{satir}</table></div></div>")


def kelime_html(kelime: str) -> str:
    w = words(kelime)
    if not w:
        return '<div class="es"><div class="kart">Bir kelime yazın.</div></div>'
    k = w[0]
    kay = _pu().kaynak
    emb = kay.emb
    r = {"word": k, "steps": []}
    for a in kay.bpe.merge_steps(k):
        g = [p.replace("</w>", "") for p in a if p != "</w>"]
        if not r["steps"] or g != r["steps"][-1]:
            r["steps"].append(g)
    kok = stem(k, set(emb.w2i))
    if emb.word_vector(k) is None:
        komsu = "<p>Bu kelimenin vektörü kurulamadı.</p>"
    else:
        durum = "sözlükte" if k in emb.w2i else "sözlük dışı: vektör harf parçalarından kuruldu"
        satir = "".join(f"<tr><td>{i + 1}</td><td>{escape(x)}</td><td class='sayi'>{c:.3f}</td></tr>".replace(".", ",")
                        for i, (x, c) in enumerate(emb.most_similar(k, 10)))
        komsu = (f'<p class="aciklama">{durum}</p><table class="liste"><tr><th>#</th><th>Kelime</th>'
                 f"<th>Kosinüs</th></tr>{satir}</table>")
    return ('<div class="es">'
            + _card(1, "Parçalar", f"Kökü: <b>{escape(kok)}</b>", f'<div class="merdivenler">{_ladder(r)}</div>')
            + _card(2, "En yakın 10 kelime", "Vektörü en çok aynı yöne bakan kelimeler.", komsu) + "</div>")


# ---------- arayüz ----------

def arayuz():
    """Gradio arayüzü; launch(arayuz()) ile açılır."""
    import gradio as gr

    def karsilastir(q1: str, q2: str) -> str:
        if not q1.strip() or not q2.strip():
            return '<div class="es"><div class="kart">İki soruyu da yazın.</div></div>'
        return render_html(explain(q1, q2))

    with gr.Blocks(title="EşSoru") as app:
        gr.HTML(f'<div id="baslik"><img src="{logo_data_uri()}" alt="EşSoru logosu"><h1>EşSoru</h1>'
                "<p>Aklınızdaki iki soruyu yazın. Ne kadar benzediklerini ve sistemin bu sonuca nasıl vardığını "
                "adım adım görün.</p></div>")
        with gr.Tab("İki soruyu karşılaştır"):
            with gr.Row(equal_height=True):
                q1 = gr.Textbox(label="1. soru", placeholder="Örnek: Bursum ne zaman başlayacak?")
                q2 = gr.Textbox(label="2. soru", placeholder="Örnek: Burs ödemeleri ne zaman başlıyor?")
            button = gr.Button("Karşılaştır", variant="primary", size="lg")
            with gr.Accordion(f"Hazır örnekler ({len(EXAMPLES)} soru çifti)", open=False):
                gr.Examples(EXAMPLES, [q1, q2], label="Bir çifte tıklayın, sonra Karşılaştır'a basın",
                            examples_per_page=len(EXAMPLES))
            out = gr.HTML()
            button.click(karsilastir, [q1, q2], out)
            q1.submit(karsilastir, [q1, q2], out)
            q2.submit(karsilastir, [q1, q2], out)
        with gr.Tab("Benzer soru ara"):
            sq = gr.Textbox(label="Soru", placeholder="Örnek: Burs ne zaman yatırılır?")
            sb = gr.Button("Ara", variant="primary")
            so = gr.HTML()
            sb.click(soru_ara_html, sq, so)
            sq.submit(soru_ara_html, sq, so)
        with gr.Tab("Kelime"):
            kq = gr.Textbox(label="Kelime", placeholder="Örnek: burslarımızdan")
            kb = gr.Button("İncele", variant="primary")
            ko = gr.HTML()
            kb.click(kelime_html, kq, ko)
            kq.submit(kelime_html, kq, ko)
    return app


def launch(app, share: bool = False, server_name: str | None = None) -> None:
    """Arayüzü açar. share=True herkese açık geçici bir Gradio bağlantısı verir (Colab için)."""
    import gradio as gr

    # Inter ve JetBrains Mono Türkçe harflerin hepsini düzgün çizer.
    theme = gr.themes.Soft(primary_hue="blue", secondary_hue="sky",
                           font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
                           font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"]).set(
        button_primary_background_fill=f"linear-gradient(90deg, {NAVY}, {BLUE})",
        button_primary_background_fill_hover=f"linear-gradient(90deg, {BLUE}, {NAVY})",
        button_primary_text_color="#ffffff")
    app.launch(server_name=server_name, share=share, theme=theme, css=CSS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EşSoru demosu")
    ap.add_argument("--share", action="store_true", help="herkese açık geçici Gradio bağlantısı")
    launch(arayuz(), share=ap.parse_args().share)
