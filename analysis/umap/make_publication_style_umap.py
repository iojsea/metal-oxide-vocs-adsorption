from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.font_manager import FontProperties


ROOT = Path(__file__).resolve().parent
INPUT_CSV = ROOT / "outputs" / "umap_chemical_space" / "umap_points.csv"
OUTPUT_DIR = ROOT / "outputs" / "umap_chemical_space"

FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
]

ORDER = ["Alloy+VOCs", "ads0929", "OC22"]
LABELS = {
    "Alloy+VOCs": "Alloy+VOCs",
    "ads0929": "ads0929",
    "OC22": "OC22",
}
COLORS = {
    "Alloy+VOCs": "#d24b78",
    "ads0929": "#f6a84f",
    "OC22": "#7b22b8",
}
SIZES = {
    "Alloy+VOCs": 22,
    "ads0929": 18,
    "OC22": 8,
}


def pick_chinese_font() -> FontProperties:
    for path in FONT_CANDIDATES:
        if path.exists():
            return FontProperties(fname=str(path))
    return FontProperties()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    font = pick_chinese_font()

    fig = plt.figure(figsize=(5.2, 5.9), dpi=300)
    ax = fig.add_axes([0.17, 0.46, 0.72, 0.46])

    for dataset in ORDER:
        subset = df[df["dataset"] == dataset]
        if subset.empty:
            continue
        ax.scatter(
            subset["UMAP1"],
            subset["UMAP2"],
            s=SIZES[dataset],
            c=COLORS[dataset],
            alpha=0.88,
            linewidths=0,
            label=LABELS[dataset],
            rasterized=True,
        )

    ax.set_xlabel("UMAP 1", fontsize=12, fontweight="bold")
    ax.set_ylabel("UMAP 2", fontsize=12, fontweight="bold")
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_linewidth(1.4)
        ax.spines[side].set_color("#333333")

    legend = ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        frameon=False,
        fontsize=10,
        handlelength=0.8,
        handletextpad=0.4,
        borderaxespad=0,
        markerscale=1.2,
    )
    for text in legend.get_texts():
        text.set_fontweight("bold")

    caption = "FigS3: 化学空间可视化：数据集中表面/\n吸附质组合的均匀流形近似与投影图\nUMAP"
    fig.text(
        0.08,
        0.08,
        caption,
        fontproperties=font,
        fontsize=15,
        fontweight="bold",
        ha="left",
        va="bottom",
        linespacing=1.08,
    )

    png = OUTPUT_DIR / "combined_umap_publication_style.png"
    pdf = OUTPUT_DIR / "combined_umap_publication_style.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
