"""Plot the GR normalisation shifts stored in data/derived/gr_normalisation.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "derived" / "gr_normalisation.json"
OUT = ROOT / "data" / "derived" / "gr_normalisation_shifts.png"
ORDER = ["NORDLAND GP", "HORDALAND GP", "ROGALAND GP", "SHETLAND GP", "CROMER KNOLL GP", "VIKING GP",
         "BRENT GP", "DUNLIN GP", "STATFJORD GP"]


def main():
    df = pd.DataFrame(json.loads(SRC.read_text()))
    groups = [g for g in ORDER if g in set(df.group)]
    wells = sorted(df.well.unique())
    x = np.arange(len(groups))
    w = 0.8 / len(wells)
    colors = plt.cm.tab10.colors

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    for j, well in enumerate(wells):
        d = df[df.well == well].set_index("group")
        pos = [x[i] + (j - (len(wells) - 1) / 2) * w for i, g in enumerate(groups) if g in d.index]
        gs = [g for g in groups if g in d.index]
        a1.bar(pos, d.loc[gs, "shift_applied"], w, color=colors[j], label=well)
        a2.scatter(pos, d.loc[gs, "median_gr"], color=colors[j], s=28, zorder=3)
    ref = df.drop_duplicates("group").set_index("group").reference_median
    for i, g in enumerate(groups):
        if pd.notna(ref.get(g)):
            a2.hlines(ref[g], i - .42, i + .42, colors="k", lw=2, zorder=2, label="reference median" if i == 0 else None)
        else:
            a1.text(i, 0.8, "not\nnormalised", ha="center", va="bottom", fontsize=8, color="gray")
    a1.axhline(0, c="k", lw=.8)
    a1.set(ylabel="Shift applied to GR_C (gAPI)", title="GR normalisation: shift applied per well and stratigraphic group")
    a1.legend(ncol=len(wells), fontsize=8, loc="lower right")
    a2.set(ylabel="Median GR_C before shift (gAPI)", title="Group median GR per well vs cross-well reference")
    a2.legend(fontsize=8, loc="upper left")
    a2.set_xticks(x, [g.replace(" GP", "") for g in groups])
    for a in (a1, a2):
        a.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT, dpi=140)
    print(OUT)


if __name__ == "__main__":
    main()
