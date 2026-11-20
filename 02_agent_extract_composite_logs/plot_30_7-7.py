import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ASC = Path(__file__).parent / "data" / "composite_logs" / "2026-11-19_aruss@equinor.com_444592424" / "30_7-7" / "WELL_LOG" / "30_7-7_2240D.LTI_CONTENT.ASC"
OUT = Path(__file__).parent / "30_7-7_logs.png"
SURVEY_CSV = None  # optional CSV with MD,INC,AZI; the ASC has no deviation data
TD = 5127.0

# Sodir Factpages, wellbore 30/7-7 (NPDID 390), mMD RKB
GROUPS = [(135, "NORDLAND GP"), (801, "HORDALAND GP"), (2150, "ROGALAND GP"), (2535, "SHETLAND GP"),
          (3870, "CROMER KNOLL GP"), (3878, "VIKING GP"), (4735, "DUNLIN GP"), (4884, "STATFJORD GP")]
FORMS = [(135, "Nordland (undiff.)"), (449, "UTSIRA FM"), (801, "SKADE FM"), (1167, "No formal name"),
         (2126, "GRID FM"), (2130, "No formal name"), (2150, "BALDER FM"), (2209, "SELE FM"),
         (2217, "HERMOD FM"), (2291, "SELE FM"), (2313, "HERMOD FM"), (2320, "SELE FM"),
         (2365, "LISTA FM"), (2391, "HEIMDAL FM"), (2404, "LISTA FM"), (2452, "VÅLE FM"),
         (2535, "EKOFISK FM"), (2538, "JORSALFARE FM"), (2805, "KYRRE FM"), (3569, "TRYGGVASON FM"),
         (3631, "BLODØKS FM"), (3655, "SVARTE FM"), (3870, "RØDBY FM"), (3878, "DRAUPNE FM"),
         (3924, "HEATHER FM"), (4735, "COOK FM"), (4801, "BURTON FM"), (4884, "STATFJORD GP")]

TOKEN = re.compile(r"\b([A-Z]{2,4})\s+(-?\d*\.?\d+)(?=\s|$)")


def read_runs(path):
    runs, tool, rows, cur, in_data = {}, None, [], None, False
    for line in path.read_text(errors="ignore").splitlines():
        if line.lstrip().startswith("TOOL :"):
            tool = line.split(":", 1)[1].strip()
        elif "MULTIPLY SAMPLED DATA" in line:
            in_data, rows, cur = True, [], None
        elif "LAST DEPTH" in line:
            if in_data:
                runs[tool] = pd.DataFrame(rows)
            in_data = False
        elif in_data and not line.strip().startswith("---"):
            if line.lstrip().startswith("DEPT"):
                cur = {}
                rows.append(cur)
            if cur is not None:
                cur.update({k: float(v) for k, v in TOKEN.findall(line)})
    return {k: v.replace(-999.25, np.nan).sort_values("DEPT").reset_index(drop=True) for k, v in runs.items()}


def tvd_function(csv):
    sv = pd.read_csv(csv)
    md = sv.MD.to_numpy(float)
    i = np.radians(sv.INC.to_numpy(float))
    a = np.radians(sv.AZI.to_numpy(float))
    dl = np.arccos(np.clip(np.cos(i[1:] - i[:-1]) - np.sin(i[:-1]) * np.sin(i[1:]) * (1 - np.cos(a[1:] - a[:-1])), -1, 1))
    rf = np.where(dl > 1e-9, np.tan(dl / 2) / np.where(dl > 1e-9, dl / 2, 1), 1.0)
    tvd = np.concatenate([[0], np.cumsum((md[1:] - md[:-1]) / 2 * (np.cos(i[:-1]) + np.cos(i[1:])) * rf)])
    return lambda m: np.interp(m, md, tvd)


runs = read_runs(ASC)
isf = runs["ISF/BHC/GR (COMPOSITED)"]
dll = runs["DLL/MSFL/GR (COMPOSITED)"]
fdc = runs["FDC/CNL/GR (COMPOSITED)"]
dll["CALI"] = dll["CALI"].replace(0, np.nan)
for name, df in runs.items():
    print(f"{name}: {len(df)} samples, {df.DEPT.min():.1f}-{df.DEPT.max():.1f} m")

if SURVEY_CSV:
    to_y, ylabel = tvd_function(SURVEY_CSV), "TVD RKB (m)"
else:
    to_y, ylabel = (lambda m: np.asarray(m, float)), "MD RKB (m)  (no survey: TVD not available)"
    print("No deviation survey supplied; plotting against MD.")

fig, ax = plt.subplots(1, 6, sharey=True, figsize=(16, 13),
                       gridspec_kw={"width_ratios": [1.6, 1, 1, 1, 1, 1], "wspace": 0.05})
ymax = to_y(max(isf.DEPT.max(), fdc.DEPT.max()))
ax[0].set_ylim(ymax + 30, to_y(100))
ax[0].set_ylabel(ylabel)


def spans(tops, x0, x1, axis, cmap):
    for n, (t, name) in enumerate(tops):
        base = tops[n + 1][0] if n + 1 < len(tops) else TD
        y0, y1 = to_y(t), to_y(base)
        axis.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc=cmap(n % 10), ec="k", lw=.4, alpha=.6))
        if y1 - y0 > 45:
            axis.text((x0 + x1) / 2, (y0 + y1) / 2, name, ha="center", va="center", fontsize=6)


ax[0].set_xlim(0, 1)
ax[0].set_xticks([])
spans(GROUPS, 0.0, 0.45, ax[0], plt.cm.Set3)
spans(FORMS, 0.45, 1.0, ax[0], plt.cm.Pastel1)
ax[0].set_title("Lithostratigraphy\n(Group | Formation)", fontsize=9)

ax[1].semilogx(isf.HRD, to_y(isf.DEPT), "r", label="HRD (=ILD)")
ax[1].semilogx(isf.HRM, to_y(isf.DEPT), "b", label="HRM (=SFLU)")
ax[1].semilogx(isf.HRS, to_y(isf.DEPT), "g", label="HRS")
ax[1].semilogx(dll.LLD, to_y(dll.DEPT), "k--", label="LLD")
ax[1].semilogx(dll.MSFL, to_y(dll.DEPT), "m:", label="MSFL")
ax[1].set_xlim(0.2, 200)
ax[1].set_title("Resistivity (ohm.m)", fontsize=9)
ax[1].legend(fontsize=6)

ax[2].plot(fdc.RHOB, to_y(fdc.DEPT), "r", label="RHOB")
ax[2].plot(isf.HRHO, to_y(isf.DEPT), "k:", label="HRHO")
ax[2].set_xlim(1.5, 3.0)
ax[2].set_title("Density (g/cm3)", fontsize=9)
ax[2].legend(fontsize=6)

ax[3].plot(isf.DT, to_y(isf.DEPT), "b", label="DT")
ax[3].plot(isf.HDT, to_y(isf.DEPT), "k:", label="HDT")
ax[3].set_xlim(40, 200)
ax[3].set_title("Sonic (us/ft)", fontsize=9)
ax[3].legend(fontsize=6)

ax[4].plot(fdc.CALI, to_y(fdc.DEPT), "k", label="CALI (FDC)")
ax[4].plot(dll.CALI, to_y(dll.DEPT), "c", label="CALI (DLL)")
ax[4].set_xlim(4, 24)
ax[4].set_title("Caliper (in)", fontsize=9)
ax[4].legend(fontsize=6)

bad = fdc[fdc.DRHO.abs() > 0.10]
ax[5].plot(fdc.DRHO, to_y(fdc.DEPT), "g")
ax[5].plot(bad.DRHO, to_y(bad.DEPT), "ro", ms=4)
for v in (-0.10, 0.10):
    ax[5].axvline(v, color="r", ls="--", lw=.7)
ax[5].set_xlim(-0.3, 0.3)
ax[5].set_title("DRHO (g/cm3)", fontsize=9)

for a_ in ax:
    a_.grid(alpha=.3)
    for t, _ in FORMS:
        a_.axhline(to_y(t), color="gray", lw=.3, ls="--")
    for t, _ in GROUPS:
        a_.axhline(to_y(t), color="k", lw=.7)
fig.suptitle("Well 30/7-7 - composite logs with Sodir lithostratigraphy", y=0.92)
plt.savefig(OUT, dpi=150, bbox_inches="tight")
print("Saved", OUT)
