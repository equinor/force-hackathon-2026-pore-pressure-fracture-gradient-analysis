"""Plot 30/7-3 composite logs (caliper, pseudo-density, sonic, resistivity) vs TVD MSL with tops.

Depths: MD RKB -> TVD RKB (minimum curvature from the deviation survey) -> TVD MSL (KB = 24 m).
No density tool was run in this well; the density track is a Gardner estimate from sonic.
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "composite_logs"
LOG = BASE / "2026-11-19_aruss@equinor.com_444592424" / "30_7-3" / "WELL_LOG" / "30_7-3_2238D.LTI_CONTENT.ASC"
DEV = BASE / "2026-11-19_aruss@equinor.com_1046852617" / "30_7-3" / "WELL_PATH" / "30_7-3_2238DEV.ASC"
OUT_PNG = ROOT / "30_7-3_logs_TVDMSL.png"
OUT_JSON = ROOT / "30_7-3_logs_qc.json"

KB = 24.0  # RKB above MSL (m)
CONDUCTOR_SHOE_MD = 159.0
NULL = -999.25

# Sodir Factpages, wellbore 30/7-3 (NPDID 386), mMD RKB
GROUPS = [(124, "NORDLAND GP"), (779, "HORDALAND GP"), (2114, "ROGALAND GP"), (2539, "SHETLAND GP"),
          (3838, "CROMER KNOLL GP")]
FORMS = [(124, "Nordland (undiff.)"), (446, "UTSIRA FM"), (779, "SKADE FM"), (1122, "No formal name"),
         (1994, "GRID FM"), (2018, "No formal name"), (2062, "GRID FM"), (2099, "No formal name"),
         (2114, "BALDER FM"), (2143, "INTRA BALDER FM SS"), (2175, "BALDER FM"), (2180, "SELE FM"),
         (2187, "HERMOD FM"), (2280, "SELE FM"), (2386, "LISTA FM"), (2447, "VÅLE FM"),
         (2539, "EKOFISK FM"), (2542, "JORSALFARE FM"), (2822, "KYRRE FM"), (3475, "TRYGGVASON FM"),
         (3633, "BLODØKS FM"), (3665, "SVARTE FM"), (3838, "RØDBY FM")]

TOKEN = re.compile(r"\b([A-Z]{2,4})\s+(-?\d*\.?\d+)(?=\s|$)")


def read_log(path):
    recs, cur = [], None
    for line in path.read_text(errors="ignore").splitlines():
        for key, val in TOKEN.findall(line):
            if key == "DEPT":
                cur = {"DEPT": float(val)}
                recs.append(cur)
            elif cur is not None and key in {"CALI", "HCAL", "ILD", "HRD", "SFL", "HRM", "SP", "DT", "HDT", "GR", "HGR"}:
                cur[key] = float(val)
    curves = {}
    for k in ["DEPT", "CALI", "HCAL", "ILD", "HRD", "SFL", "HRM", "SP", "DT", "HDT", "GR", "HGR"]:
        a = np.array([r.get(k, np.nan) for r in recs], dtype=float)
        curves[k] = np.where(a <= NULL + 0.01, np.nan, a)
    return curves


def read_survey(path):
    rows = []
    for line in path.read_text().split("CDMETH")[0].splitlines():
        p = line.split()
        if len(p) == 3 and re.match(r"-?\d", p[0]):
            rows.append([float(x) for x in p])
    return np.array(rows)


def min_curvature_tvd(survey):
    md, inc, azi = survey[:, 0], np.radians(survey[:, 1]), np.radians(survey[:, 2])
    tvd = [md[0]]  # first station is at 0 deg inclination: TVD = MD above it
    for i in range(1, len(md)):
        cos_dl = np.cos(inc[i] - inc[i - 1]) - np.sin(inc[i - 1]) * np.sin(inc[i]) * (1 - np.cos(azi[i] - azi[i - 1]))
        dl = np.arccos(np.clip(cos_dl, -1, 1))
        rf = 1.0 if dl < 1e-9 else 2 / dl * np.tan(dl / 2)
        tvd.append(tvd[-1] + (md[i] - md[i - 1]) / 2 * (np.cos(inc[i - 1]) + np.cos(inc[i])) * rf)
    return md, np.array(tvd)


def main():
    d = read_log(LOG)
    md = d["DEPT"]
    sv_md, sv_tvd = min_curvature_tvd(read_survey(DEV))

    def to_tvdmsl(m):
        m = np.asarray(m, dtype=float)
        return np.where(m < sv_md[0], m, np.interp(m, sv_md, sv_tvd)) - KB

    z = to_tvdmsl(md)

    # Cross-check against the TVD column delivered in the survey file
    col = np.array([[float(x) for x in l.split()] for l in DEV.read_text().split("CDMETH")[1].splitlines()
                    if re.match(r"\s+\d", l) and len(l.split()) == 4])
    tvd_err = np.abs(np.interp(col[:, 0], sv_md, sv_tvd) - col[:, 3]).max()

    dt = np.where(np.isnan(d["HDT"]), d["DT"], d["HDT"])
    rho = 0.23 * (1e6 / dt) ** 0.25  # Gardner, Vp in ft/s -> g/cm3
    rho = np.where(md < CONDUCTOR_SHOE_MD + 1, np.nan, rho)  # sonic in casing is the steel arrival

    # --- plot ---
    fig, ax = plt.subplots(1, 5, figsize=(15, 13), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.3]})
    ax[0].plot(d["CALI"], z, "k.-")
    ax[0].axvline(12.25, c="r", ls="--", lw=.8, label="12 1/4\" bit")
    ax[0].axvline(17.5, c="m", ls="--", lw=.8, label="17 1/2\" bit")
    ax[0].set(title="Caliper (in)", xlim=(6, 20))
    ax[0].legend(fontsize=7, loc="lower right")
    ax[0].axhspan(z[0] - 5, to_tvdmsl(2549.9) - 1, color="orange", alpha=.15)
    ax[0].axhspan(to_tvdmsl(3599.9) + 1, z[-1] + 5, color="orange", alpha=.15)
    ax[0].text(.5, 0.05, "no caliper\n(shaded)", transform=ax[0].transAxes, ha="center", fontsize=7)

    ax[1].plot(rho, z, "g.--")
    ax[1].set(title="Density (g/cm3)\nGARDNER ESTIMATE from sonic\n(no RHOB / DRHO recorded)", xlim=(1.6, 2.9))
    ax[2].plot(d["DT"], z, "b.-", label="DT")
    ax[2].plot(d["HDT"], z, "c.", ms=3, label="HDT (edited)")
    ax[2].set(title="Sonic (us/ft)", xlim=(40, 240))
    ax[2].legend(fontsize=7)
    ax[3].plot(d["ILD"], z, "r.-", label="ILD (deep)")
    ax[3].plot(d["SFL"], z, "g.-", label="SFL (shallow)")
    ax[3].set(title="Resistivity (ohm.m)", xscale="log", xlim=(.2, 20))
    ax[3].legend(fontsize=7)

    for m, name in FORMS:
        zt = float(to_tvdmsl(m))
        for a in ax[:4]:
            a.axhline(zt, c="gray", lw=.4, ls=":")
        ax[4].axhline(zt, c="gray", lw=.4)
        ax[4].text(.02, zt, f"{name}  {zt:.0f}", fontsize=6, va="bottom")
    for m, name in GROUPS:
        zt = float(to_tvdmsl(m))
        for a in ax[:4]:
            a.axhline(zt, c="k", lw=1)
        ax[4].axhline(zt, c="k", lw=1.2)
        ax[4].text(.98, zt, name, fontsize=7, va="bottom", ha="right", weight="bold")
    ax[4].set(title="Lithostratigraphy (Sodir)\nlabel = TVD MSL (m)", xticks=[], xlim=(0, 1))
    ax[0].set_ylabel("TVD MSL (m)")
    ax[0].set_ylim(np.nanmax(z) + 30, np.nanmin(z) - 10)
    for a in ax[:4]:
        a.grid(alpha=.3)
    fig.suptitle("30/7-3 composite logs vs TVD MSL (KB 24 m, minimum curvature; log print samples ~50 m)")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)

    # --- resolution & QC ---
    step = np.diff(md)
    print("log samples:", len(md), "MD", md[0], "->", md[-1])
    print("step changes (MD m):", [(round(md[i], 3), round(md[i + 1], 3), round(s, 2))
                                  for i, s in enumerate(step) if abs(s - 49.99) > 0.5])
    print("survey stations:", len(read_survey(DEV)), "max TVD diff vs file column (m):", round(tvd_err, 4))
    print("TVD MSL range:", round(float(np.nanmin(z)), 1), "->", round(float(np.nanmax(z)), 1))
    print("tops TVD MSL:", {n: round(float(to_tvdmsl(m)), 1) for m, n in FORMS})

    nan_cal = np.isnan(d["CALI"])
    cal_ok = md[~nan_cal]
    cal = d["CALI"][~nan_cal]
    issues = [
        ("No density log", "RHOB is not recorded (tools: BHC/ISF/GR/SP/CALI). Density track is a Gardner estimate from sonic."),
        ("No density correction", "DRHO is not recorded, so density quality cannot be assessed; only the caliper is available."),
        ("Caliper missing", f"CALI null at MD {md[nan_cal].min():.0f}-2500 m and {md[nan_cal & (md > 3000)].min():.0f}-{md[-1]:.0f} m (no caliper in ISF/BHC/GR-4). Washouts cannot be excluded."),
        ("Caliper in gauge 2550-3550 m", f"CALI {cal.min():.2f}-{cal.max():.2f} in for a 12 1/4 in bit: no washout at the sampled points; 50 m sampling can miss thin washouts."),
        ("Data above seabed", "Samples at 115.05/115.20 m MD lie above seabed (123.5 m MD); GR = -0.157 is non-physical, DT ~60 us/ft."),
        ("Cased-hole sonic/GR 115-160 m", "DT 56-60 us/ft is the steel/casing arrival; GR attenuated in the 30 in conductor (shoe 159 m)."),
        ("Sonic spikes / cycle skipping", "DT 203.7 (700 m), 188.4 (1600 m), 202.4 (1750 m) us/ft; UT mode above 1600 m; DT gap 3774-3780 m. HDT is the edited curve."),
        ("Anomaly near 3650 m", "DT 98 us/ft and ILD 1.4 ohm.m vs ~77/3.2 above and below, no caliper; coincides with Blodoks Fm (3633-3665 m MD)."),
        ("Duplicate resistivity curves", "HRD = ILD and HRM = SFL in all samples (copies, not independent)."),
        ("SP normalised", "SP normalised to 0-100 mV and shifted at 930, 1606, 1632, 2649, 3569 m: not quantitative."),
        ("Merged runs", "Artificial merge points: GR at 2640 m, DT at 683 m; resolution/tool response changes across 5 runs."),
        ("Survey coverage", "Deviation survey covers 122.4-3954 m MD; TVD above 122.4 m assumed vertical, none below 3954 m (TD 4044 m)."),
    ]
    OUT_JSON.write_text(json.dumps([{"issue": {"name": n, "description": t}} for n, t in issues], indent=2, ensure_ascii=False),
                        encoding="utf-8")


if __name__ == "__main__":
    main()
