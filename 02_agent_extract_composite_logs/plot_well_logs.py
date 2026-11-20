"""Plot TVD, density, sonic and resistivity for well 30/7-2 with QC and well tops.

Reads every curve set of the LIS file (hybrid/composite, sonic, DLL, density),
converts MD to TVD with the well-path table, overlays lithostratigraphic tops
(Sodir/NPD Factpages, wellbore 30/7-2, mMD RKB), screens the density log with
caliper and density correction (DRHO), and reports resolution and quality issues.

Usage: python scripts/plot_well_logs.py [LTI_FILE] [DEV_ASC_FILE] [OUTPUT_PNG]
Also writes <OUTPUT_PNG stem>_qc.json next to the PNG.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dlisio import lis

ROOT = Path(__file__).resolve().parents[1] / "composite_logs"
DEFAULT_LTI = ROOT / "2026-11-19_aruss@equinor.com_444592424/30_7-2/WELL_LOG/30_7-2_2237D.LTI"
DEFAULT_DEV = ROOT / "2026-11-19_aruss@equinor.com_1046852617/30_7-2/WELL_PATH/30_7-2_2237DEV.ASC"
NULL = -999.25

# Sodir/NPD Factpages, wellbore 30/7-2, "Lithostratigraphy" (top, mMD RKB).
# The LIS file contains no tops. Sele/Hermod are listed twice by Sodir.
TOPS = [
    (134, "NORDLAND GP", "GP"),
    (444, "UTSIRA FM", "FM"),
    (655, "NO FORMAL NAME", "FM"),
    (860, "HORDALAND GP", "GP"),
    (1748, "FRIGG FM", "FM"),
    (1909, "ROGALAND GP", "GP"),
    (1909, "BALDER FM", "FM"),
    (1933, "SELE FM", "FM"),
    (1947, "HERMOD FM", "FM"),
    (2025, "SELE FM", "FM"),
    (2048, "HERMOD FM", "FM"),
    (2088, "LISTA FM", "FM"),
    (2350, "VÅLE FM", "FM"),
    (2371, "SHETLAND GP", "GP"),
    (2371, "JORSALFARE FM", "FM"),
]
TD_MD = 2591.0  # driller's TD, Factpages

# Hole size (in) from the Factpages casing table: 17 1/2" to 1010 m, 12 1/4" to 1700 m, 8 1/2" to TD.
HOLE_STEPS = [(1010.0, 17.5), (1700.0, 12.25), (np.inf, 8.5)]
CASING_SHOE_13_3_8 = 1002.0


def bit_size(md):
    out = np.full(md.shape, np.nan)
    lo = -np.inf
    for hi, size in HOLE_STEPS:
        out[(md >= lo) & (md < hi)] = size
        lo = hi
    return out


def read_curve_sets(lti_path):
    """Return {set name: {mnemonic: array}} for all curve sets in the LIS file."""
    sets = {}
    for lf in lis.load(str(lti_path)):
        for fmt in lf.data_format_specs():
            arr = lis.curves(lf, fmt)
            data = {n.strip(): np.asarray(arr[n], dtype=float) for n in arr.dtype.names}
            for n, v in data.items():
                if n != "DEPT":
                    data[n] = np.where(np.isclose(v, NULL) | (v <= -900), np.nan, v)
            if "HRHO" in data:
                sets["hybrid"] = data
            elif "RHOB" in data:
                sets["density_run"] = data
            elif "LLD" in data:
                sets["dll_run"] = data
            elif "DT" in data:
                sets["sonic_run"] = data
    return sets


def read_md_tvd(dev_path):
    """Parse the MD/DX/DY/TVD table that follows the CDMETH line."""
    md, tvd = [], []
    in_table = False
    for line in Path(dev_path).read_text().splitlines():
        if line.startswith("CDMETH"):
            in_table = True
            continue
        parts = line.split()
        if in_table and len(parts) == 4 and not line.startswith("#"):
            md.append(float(parts[0]))
            tvd.append(float(parts[3]))
    return np.array(md), np.array(tvd)


def segments(depth, mask, min_len=0.0, merge_gap=0.0):
    """Contiguous (top, base) depth intervals where mask is True."""
    idx = np.where(mask)[0]
    if not len(idx):
        return []
    step = np.median(np.diff(depth))
    out, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if depth[i] - depth[prev] > merge_gap + 1.5 * step:
            out.append((depth[start], depth[prev]))
            start = i
        prev = i
    out.append((depth[start], depth[prev]))
    return [(float(a), float(b)) for a, b in out if b - a >= min_len]


def fmt_intervals(intervals, limit=12):
    txt = "; ".join(f"{a:.0f}-{b:.0f} m" for a, b in intervals[:limit])
    return txt + (f"; +{len(intervals) - limit} more" if len(intervals) > limit else "")


def coverage(depth, values):
    ok = ~np.isnan(values)
    return (float(depth[ok].min()), float(depth[ok].max())) if ok.any() else None


def resolution_report(sets):
    h = sets["hybrid"]
    d = h["DEPT"]
    steps = {name: (float(np.median(np.diff(s["DEPT"]))), float(np.min(np.diff(s["DEPT"]))),
                    float(np.max(np.diff(s["DEPT"])))) for name, s in sets.items()}
    cov = {k: coverage(d, h[k]) for k in
           ["HGR", "HDT", "HPHI", "HCAL", "HRHO", "HDRH", "HRD", "HRM", "HRS"]}
    # Straight-line (interpolated) runs: second difference ~ 0 over several metres.
    tol = {"HDT": 0.02, "HRD": 0.002, "HRM": 0.002, "HCAL": 0.005}
    linear = {}
    for n, t in tol.items():
        ok = ~np.isnan(h[n])
        dep, v = d[ok], h[n][ok]
        m = np.zeros(len(v), bool)
        m[1:-1] = np.abs(np.diff(v, 2)) < t
        linear[n] = segments(dep, m, min_len=10.0)
    return steps, cov, linear


def build_issues(sets, md_tab, tvd_tab):
    h = sets["hybrid"]
    d = h["DEPT"]
    cal, drho, rho = h["HCAL"], h["HDRH"], h["HRHO"]
    bit = bit_size(d)
    valid = ~np.isnan(cal) & ~np.isnan(rho)
    openhole = d >= CASING_SHOE_13_3_8 + 1.0
    issues = []

    # 1. Washouts (caliper well above bit size) -> density reads low / unreliable.
    wo = segments(d, valid & openhole & (cal - bit > 1.5), min_len=2.0, merge_gap=3.0)
    wo_mask = np.zeros(len(d), bool)
    for a, b in wo:
        wo_mask |= (d >= a) & (d <= b)
    big = [(a, b) for a, b in wo if b - a >= 10]
    issues.append({"issue": {
        "name": "Hole washout / enlarged borehole (caliper > bit size + 1.5 in)",
        "description": (
            f"{len(wo)} intervals >=2 m where HCAL exceeds bit size by >1.5 in (12.25 in hole to 1700 m, "
            f"8.5 in below); {wo_mask[valid].mean():.0%} of the valid density interval. Largest: "
            f"{fmt_intervals(big)}. In 1051-1080 m caliper reaches {np.nanmax(cal[(d > 1051) & (d < 1080)]):.1f} in "
            f"and HRHO drops to {np.nanmin(rho[(d > 1051) & (d < 1080)]):.2f} g/cm3 (DRHO down to "
            f"{np.nanmin(drho[(d > 1051) & (d < 1080)]):.3f}). Density, neutron porosity and sonic are unreliable "
            "in these intervals; do not use them for pore-pressure/overburden calibration without editing.")}})

    # 2. DRHO beyond +-0.10 g/cm3 (compensation failed). Exclude TD saturation handled separately.
    td_sat = (drho < -0.45)
    bad = segments(d, ~np.isnan(drho) & (np.abs(drho) > 0.10) & ~td_sat, min_len=0.0, merge_gap=5.0)
    issues.append({"issue": {
        "name": "Density correction (DRHO) exceeds +/-0.10 g/cm3",
        "description": (
            f"|HDRH| > 0.10 g/cm3 at {fmt_intervals(bad)} (min {np.nanmin(drho[~td_sat]):.3f}). Intervals at "
            "1688-1693 m (immediately above/at the 9 5/8 in shoe at 1690 m with caliper 10.7-12.4 in) and 1067 m "
            "(washout) show the largest corrections; HRHO is under-read there. Values beyond +/-0.10 indicate poor "
            "pad contact/mudcake and the bulk density should be flagged or replaced.")}})

    # 3. Moderate positive DRHO in good hole (mud weight / barite / mudcake).
    pos = segments(d, ~np.isnan(drho) & (drho > 0.05) & (cal - bit < 0.5) & openhole, min_len=1.0, merge_gap=2.0)
    if pos:
        pos_all = d[(drho > 0.05) & (cal - bit < 0.5) & openhole]
        p5, p95 = np.percentile(pos_all, [5, 95])
        issues.append({"issue": {
            "name": "Persistent positive density correction in in-gauge hole",
            "description": (
                f"HDRH between +0.05 and +{np.nanmax(drho):.3f} g/cm3 over {len(pos)} intervals "
                f"(90% of them within {p5:.0f}-{p95:.0f} m, Rogaland/Shetland Gp) while caliper is "
                "in gauge (7.9-8.7 in vs 8.5 in bit). Suggests heavy-mud/barite or mudcake effects rather than "
                "hole geometry; the density is applying large corrections (>0.05) and carries higher uncertainty.")}})

    # 4. DRHO saturated at TD.
    sat = segments(d, td_sat, min_len=0.0)
    if sat:
        a, b = sat[-1]
        issues.append({"issue": {
            "name": "Density correction saturated at TD",
            "description": (
                f"HDRH is pinned at about -0.50 g/cm3 from {a:.1f} to {b:.1f} m (bottom of density run; HRHO "
                f"~{np.nanmean(rho[(d >= a) & (d <= b)]):.2f} g/cm3). This is a tool-limit/bottom-hole artifact "
                "and the density in this interval is invalid.")}})

    # 5. Casing shoe / cased-hole readings at top of open-hole logs.
    sh = (d > 995) & (d < CASING_SHOE_13_3_8 + 2)
    issues.append({"issue": {
        "name": "Open-hole logs start inside 13 3/8 in casing",
        "description": (
            f"HRHO/HRD/HCAL begin at {d[valid].min():.1f} m, 6 m above the 13 3/8 in casing shoe at 1002 m. "
            f"At 1000.4-1001.6 m HRD spikes to {np.nanmax(h['HRD'][sh]):.0f} ohm.m and HDRH reaches "
            f"{np.nanmin(drho[sh]):.2f} g/cm3 (casing steel effect). Exclude data above ~1002 m.")}})

    # 6. Depth below TD.
    issues.append({"issue": {
        "name": "Log depths extend below driller's TD",
        "description": (
            f"Curves (GR, sonic, caliper, HRD/HRM) continue to {d.max():.1f} m while the Sodir driller's TD is "
            f"{TD_MD:.0f} m MD (+{d.max() - TD_MD:.0f} m); density/neutron end at {np.nanmax(d[valid]):.1f} m "
            f"(+{np.nanmax(d[valid]) - TD_MD:.0f} m). Indicates a logger-vs-driller depth difference or "
            "extrapolated/padded data (HRD and HRM are perfectly linear over 2587-2600 m). Sodir tops are "
            "driller's depths; the Frigg top (1748 m) coincides with the resistivity/GR change in the logs, so "
            "no large shift is evident, but a few-metre logger-vs-driller offset cannot be excluded.")}})

    # 7. Resistivity set composition.
    hrd_eq = np.nanmax(np.abs(h["HRD"] - h["ILD"]))
    hrm_eq = np.nanmax(np.abs(h["HRM"] - h["SN"]))
    dll = sets["dll_run"]
    lld_i = np.interp(d, dll["DEPT"], dll["LLD"], left=np.nan, right=np.nan)
    both = ~np.isnan(lld_i) & ~np.isnan(h["HRD"])
    ratio = np.nanmedian(h["HRD"][both] / lld_i[both])
    issues.append({"issue": {
        "name": "Hybrid resistivity curves are duplicates of IES curves; DLL not merged",
        "description": (
            f"HRD == ILD (max abs diff {hrd_eq:.3g}) and HRM == SN (max abs diff {hrm_eq:.3g}) over the full "
            f"{d[~np.isnan(h['HRD'])].min():.0f}-{d[~np.isnan(h['HRD'])].max():.0f} m, so 'deep/medium' are "
            "induction and short-normal curves from the IES run. The dual-laterolog run (LLD/LLS/MSFL, "
            f"1681-2084 m) is not merged: HRD/LLD median ratio = {ratio:.2f} there, and HRS (shallow) exists "
            "only in 1681-2084 m. Resistivity measurement type and depth of investigation change with depth.")}})

    # 8. MSFL pre-log padding.
    hrs = h["HRS"]
    pad = (d >= 1680.9) & (d <= 1686.3) & ~np.isnan(hrs)
    if pad.any():
        issues.append({"issue": {
            "name": "Shallow resistivity (HRS/MSFL) starts with stuck low values",
            "description": (
                f"HRS is 0.198-0.205 ohm.m (almost constant) at 1681.0-1686.3 m before the DLL run's other "
                "curves start; treat as padding/tool-not-in-hole. Elsewhere HRS differs from MSFL "
                "(not a copy), so depth alignment of the merged curve is uncertain.")}})

    # 9. Sonic resolution / interpolation in the shallow, un-calipered section.
    son = sets["sonic_run"]
    hd = h["HDT"]
    ok = ~np.isnan(hd)
    dep, v = d[ok], hd[ok]
    m = np.zeros(len(v), bool)
    m[1:-1] = np.abs(np.diff(v, 2)) < 0.02
    sonic_lin = segments(dep, m, min_len=10.0)
    issues.append({"issue": {
        "name": "Sonic reads steel casing and is flat-lined/interpolated in 405-920 m",
        "description": (
            f"405-480 m: HDT is ~{np.nanmedian(hd[(d > 405) & (d < 480)]):.0f} us/ft, the steel-casing arrival "
            "(20 in casing shoe at 482 m), not formation. 482-920 m: HDT is sampled every 0.15 m but is perfectly "
            f"straight-line over {fmt_intervals(sonic_lin[:8])} (482-617 m = 135 m long) and plateaus at ~156 us/ft "
            f"(5-95%: {np.nanpercentile(hd[(d > 482) & (d < 860)], 5):.0f}-"
            f"{np.nanpercentile(hd[(d > 482) & (d < 860)], 95):.0f} us/ft) while raw DT varies 150-190 us/ft, i.e. "
            "HDT is clamped/interpolated. Real vertical resolution is metres to tens of metres, not 0.15 m; no "
            "caliper or density exist above 996 m to qualify the section. Use for compaction trends only.")}})

    # 10. Sonic raw vs edited.
    dt = np.interp(d, son["DEPT"], son["DT"], left=np.nan, right=np.nan)
    diff = hd - dt
    dm = ~np.isnan(diff)
    issues.append({"issue": {
        "name": "Hybrid sonic (HDT) differs from raw sonic (DT)",
        "description": (
            f"HDT differs from DT by up to {np.nanmax(np.abs(diff)):.0f} us/ft (median abs "
            f"{np.nanmedian(np.abs(diff[dm])):.1f}); only {np.nanmean(np.abs(diff[dm]) < 0.01):.1%} of samples "
            f"are identical. Raw DT ranges {np.nanmin(dt):.0f}-{np.nanmax(dt):.0f} us/ft versus HDT "
            f"{np.nanmin(hd):.0f}-{np.nanmax(hd):.0f}; HDT is an edited/despiked composite. Edits are not "
            "documented in the file.")}})

    # 11. Caliper under-gauge reading.
    ug = valid & openhole & (d < 1690) & (cal - bit < -0.4)
    issues.append({"issue": {
        "name": "Caliper reads under bit size in 12 1/4 in section",
        "description": (
            f"HCAL median {np.nanmedian(cal[(d > 1085) & (d < 1630)]):.2f} in versus 12.25 in bit over 1085-1630 m "
            f"({ug.sum() * np.median(np.diff(d)):.0f} m of hole). Mudcake build-up/caliper calibration offset; "
            "washout screening used the nominal bit size so washouts may be under-estimated by ~0.5 in.")}})

    # 12. Coverage mismatch / no caliper for sonic and neutron.
    issues.append({"issue": {
        "name": "Neutron porosity (HPHI) outside physical range in shallow section",
        "description": (
            f"HPHI covers {np.nanmin(d[~np.isnan(h['HPHI'])]):.0f}-{np.nanmax(d[~np.isnan(h['HPHI'])]):.0f} m with "
            f"values up to {np.nanmax(h['HPHI']):.0f} p.u. (>60 p.u. at 482-499 m) and a negative value "
            f"({np.nanmin(h['HPHI']):.2f} p.u.) at 1040 m; there is no caliper or density to validate it.")}})
    return issues, wo


def main():
    lti = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LTI
    dev = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_DEV
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("well_logs_30_7-2.png")

    sets = read_curve_sets(lti)
    h = sets["hybrid"]
    md = h["DEPT"]
    md_tab, tvd_tab = read_md_tvd(dev)
    tvd = np.interp(md, md_tab, tvd_tab, left=np.nan, right=np.nan)
    to_tvd = lambda x: np.interp(x, md_tab, tvd_tab)

    issues, washouts = build_issues(sets, md_tab, tvd_tab)
    steps, cov, linear = resolution_report(sets)

    # --- Plot ---
    ymin, ymax = np.nanmin(tvd), np.nanmax(tvd)
    fig, axes = plt.subplots(1, 6, figsize=(17, 14), sharey=True,
                             gridspec_kw={"width_ratios": [1.5, 1, 1, 1, 1, 1.2]})
    ax_lith, ax_cal, ax_drho, ax_rho, ax_dt, ax_res = axes

    # Lithostratigraphy strip: group column (left) and formation column (right).
    group_colors = {"NORDLAND GP": "#f2e2a8", "HORDALAND GP": "#d8e4a8", "ROGALAND GP": "#a9d1c5",
                    "SHETLAND GP": "#c0b4d9"}
    for top, name, kind in TOPS:
        if kind == "GP":
            gbase = next((t[0] for t in TOPS if t[2] == "GP" and t[0] > top), md.max())
            ax_lith.add_patch(plt.Rectangle((0, to_tvd(top)), 0.42, to_tvd(gbase) - to_tvd(top),
                                            color=group_colors[name], ec="k", lw=0.6))
            ax_lith.text(0.21, to_tvd((top + gbase) / 2), name.replace(" GP", " Gp"), rotation=90,
                         ha="center", va="center", fontsize=8)
    fm_colors = plt.cm.Pastel1(np.linspace(0, 1, 9))
    fm_i = 0
    for top, name, kind in TOPS:
        if kind != "FM":
            continue
        base_fm = next((t[0] for t in TOPS if t[0] > top), md.max())
        ax_lith.add_patch(plt.Rectangle((0.42, to_tvd(top)), 0.58, to_tvd(base_fm) - to_tvd(top),
                                        color=fm_colors[fm_i % 9], ec="k", lw=0.5))
        thick = to_tvd(base_fm) - to_tvd(top)
        ax_lith.text(0.71, to_tvd((top + base_fm) / 2), name.title().replace(" Fm", " Fm"),
                     ha="center", va="center", fontsize=7 if thick > 12 else 5.5)
        fm_i += 1
    ax_lith.set_xlim(0, 1)
    ax_lith.set_xticks([])
    ax_lith.set_xlabel("Lithostratigraphy\n(Sodir Factpages)")

    # Caliper vs bit size.
    ax_cal.plot(h["HCAL"], tvd, color="tab:purple", lw=0.7, label="HCAL")
    bit_plot = np.where(md >= 996, bit_size(md), np.nan)
    ax_cal.plot(bit_plot, tvd, color="k", lw=0.8, ls="--", label="Bit size")
    ax_cal.set_xlim(6, 18)
    ax_cal.set_xlabel("Caliper (in)\norange = washout (CALI > bit + 1.5 in)")
    ax_cal.legend(loc="lower right", fontsize=7)

    # Density correction.
    ax_drho.plot(h["HDRH"], tvd, color="tab:brown", lw=0.7)
    ax_drho.axvline(0, color="grey", lw=0.5)
    ax_drho.axvspan(-0.6, -0.10, color="red", alpha=0.12)
    ax_drho.axvspan(0.10, 0.2, color="red", alpha=0.12)
    ax_drho.set_xlim(-0.3, 0.15)
    ax_drho.set_xlabel("Density corr. DRHO (g/cm³)\n(shaded: |DRHO|>0.10)")

    # Density.
    ax_rho.plot(h["HRHO"], tvd, color="tab:red", lw=0.7)
    ax_rho.set_xlim(1.6, 3.0)
    ax_rho.set_xlabel("Bulk density HRHO (g/cm³)")

    # Sonic.
    son = sets["sonic_run"]
    tvd_son = np.interp(son["DEPT"], md_tab, tvd_tab)
    ax_dt.plot(son["DT"], tvd_son, color="0.65", lw=0.5, label="DT raw")
    ax_dt.plot(h["HDT"], tvd, color="tab:blue", lw=0.7, label="HDT hybrid")
    ax_dt.set_xlim(40, 180)
    ax_dt.set_xlabel("Sonic (µs/ft)")
    ax_dt.legend(loc="lower left", fontsize=7)

    # Resistivity.
    dll = sets["dll_run"]
    tvd_dll = np.interp(dll["DEPT"], md_tab, tvd_tab)
    pos = lambda v: np.where(v > 0, v, np.nan)
    ax_res.plot(pos(h["HRD"]), tvd, color="black", lw=0.7, label="HRD deep (=ILD)")
    ax_res.plot(pos(h["HRM"]), tvd, color="tab:green", lw=0.7, label="HRM medium (=SN)")
    ax_res.plot(pos(h["HRS"]), tvd, color="tab:orange", lw=0.7, label="HRS shallow (MSFL)")
    ax_res.plot(pos(dll["LLD"]), tvd_dll, color="tab:cyan", lw=0.6, ls="--", label="LLD (DLL run)")
    ax_res.set_xscale("log")
    ax_res.set_xlim(0.1, 1000)
    ax_res.set_xlabel("Resistivity (ohm·m)")
    ax_res.legend(loc="lower right", fontsize=6.5)

    # Tops lines and washout shading across data tracks.
    for top, name, _ in TOPS:
        for ax in axes[1:]:
            ax.axhline(to_tvd(top), color="k", lw=0.5, ls=":", alpha=0.7)
    for a, b in washouts:
        for ax in axes[1:]:
            ax.axhspan(to_tvd(a), to_tvd(b), color="orange", alpha=0.18, lw=0)
    ax_lith.set_ylabel("TVD (m RKB)")
    ax_lith.set_ylim(ymax, ymin)
    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
        ax.xaxis.set_label_position("top")
        ax.xaxis.tick_top()
    fig.suptitle("Well 30/7-2 – composite logs, QC and lithostratigraphy vs TVD (near-vertical, max 5° inclination)",
                 y=0.998)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("Saved", out.resolve())

    # --- Reports ---
    report = {"issues": issues}
    qc_path = out.with_name(out.stem + "_qc.json")
    qc_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved", qc_path.resolve())

    print("\nSampling interval per curve set [median, min, max] (m):")
    for name, s in steps.items():
        print(f"  {name:12s} {s[0]:.4f} {s[1]:.4f} {s[2]:.4f}")
    print("\nCurve coverage (m MD):")
    for k, v in cov.items():
        print(f"  {k:5s} {v[0]:7.1f} - {v[1]:7.1f}")
    print("\nStraight-line (interpolated) runs >=10 m:")
    for k, v in linear.items():
        print(f"  {k:5s} {fmt_intervals(v, 8)}")
    print("\nTops (MD -> TVD):")
    for top, name, _ in TOPS:
        print(f"  {name:15s} {top:6.0f} m MD  {float(to_tvd(top)):7.1f} m TVD")


if __name__ == "__main__":
    main()
