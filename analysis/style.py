"""Bendras grafikų stilius (vienoda spalvų schema visiems analysis/ grafikams)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"     # kategorinės spalvos (fiksuota tvarka)
GRAY, LIGHT_GRAY = "#9c9c9c", "#d9d9d9"
TEXT, TEXT2 = "#191919", "#666666"
SEQ = "Blues"                                                # nuoseklioji (dydžio) skalė — vienas atspalvis

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": TEXT2, "axes.edgecolor": LIGHT_GRAY, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "legend.frameon": False,
})


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print("  →", path.name)


def titled(ax, title, sub=None):
    """Pavadinimas kairėje + (pasirinktinai) pilkas paaiškinimas po juo."""
    ax.set_title(title, pad=22 if sub else 8)
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes, color=TEXT2, fontsize=9, va="bottom")
