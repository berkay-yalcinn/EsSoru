"""matplotlib ile SVG grafikler; ondalık ayırıcı virgül."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

plt.rcParams.update({"svg.hashsalt": "essoru", "svg.fonttype": "none", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
_VIRGUL = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))


def _kaydet(fig, yol: Path) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def dot_plot(etiketler, degerler, yol: Path, baslik: str, xetiket: str, alt=None, ust=None, cizgi=None):
    """Doğal sıfırı olmayan puanlar için yatay nokta grafiği, isteğe bağlı güven aralığıyla."""
    n = len(etiketler)
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * n + 1.0))
    y = list(range(n))[::-1]
    if alt is not None:
        for yi, a, u in zip(y, alt, ust):
            ax.plot([a, u], [yi, yi], color="#9aa5b1", lw=1.5)
    ax.plot(degerler, y, "o", color="#2f6db5")
    if cizgi is not None:
        ax.axvline(cizgi, color="#c0392b", lw=0.8, ls="--")
    ax.set_yticks(y, etiketler)
    ax.xaxis.set_major_formatter(_VIRGUL)
    ax.set_xlabel(xetiket)
    ax.set_title(baslik)
    ax.grid(axis="x", alpha=0.3)
    _kaydet(fig, yol)


def scatter_2d(noktalar, etiketler, gruplar, yol: Path, baslik: str):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    renk = plt.get_cmap("tab10")
    adlar = sorted(set(gruplar))
    for k, g in enumerate(adlar):
        idx = [i for i, x in enumerate(gruplar) if x == g]
        ax.scatter(noktalar[idx, 0], noktalar[idx, 1], s=14, color=renk(k % 10), label=g)
        for i in idx:
            ax.annotate(etiketler[i], noktalar[i], fontsize=7, xytext=(2, 2), textcoords="offset points")
    ax.xaxis.set_major_formatter(_VIRGUL)
    ax.yaxis.set_major_formatter(_VIRGUL)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(baslik)
    _kaydet(fig, yol)


def line_plot(seriler: dict, yol: Path, baslik: str, xetiket: str, yetiket: str):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for ad, ys in seriler.items():
        ax.plot(range(1, len(ys) + 1), ys, marker="o", ms=3, label=ad, lw=1)
    ax.yaxis.set_major_formatter(_VIRGUL)
    ax.set_xlabel(xetiket)
    ax.set_ylabel(yetiket)
    ax.set_title(baslik)
    if len(seriler) <= 12:
        ax.legend(fontsize=6, frameon=False)
    _kaydet(fig, yol)


def reliability_plot(dilimler: list[dict], yol: Path, baslik: str):
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], color="#9aa5b1", lw=1, ls="--")
    x = [d["ort_tahmin"] for d in dilimler]
    y = [d["gercek_oran"] for d in dilimler]
    s = [10 + 2 * d["sayi"] for d in dilimler]
    ax.scatter(x, y, s=s, color="#2f6db5")
    ax.xaxis.set_major_formatter(_VIRGUL)
    ax.yaxis.set_major_formatter(_VIRGUL)
    ax.set_xlabel("ortalama tahmin")
    ax.set_ylabel("gerçek 'aynı' oranı")
    ax.set_title(baslik)
    _kaydet(fig, yol)
