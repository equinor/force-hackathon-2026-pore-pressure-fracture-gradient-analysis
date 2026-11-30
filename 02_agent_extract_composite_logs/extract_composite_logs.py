"""Extract TVD, density, sonic and resistivity from the composite logs (LIS .LTI) of every 30/7 well.

Per well (written to extracted_composite_logs/):
  <well>_composite_logs.json  native-resolution curves on TVD MSL (raw + QC'd), tops, resolution report, QC intervals
  <well>_qc_issues.json       data-quality issues as {"issue": {"name", "description"}}
  <well>_logs.png             resistivity / sonic / density / caliper / density correction vs TVD MSL with tops
  resolution_summary.json     resolution (sampling, source and coverage) changes for all wells

Depths: MD is RKB; TVD MSL comes from the deviation survey (minimum curvature) minus KB. Tops come from the NPD/Sodir
Factpages (cached in data/derived/sodir): the LIS tape contains no tops.

Usage (repository root): python -X utf8 02_agent_extract_composite_logs/extract_composite_logs.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from well_prep import config, logs, normalize, sodir, survey, tops  # noqa: E402

OUT = ROOT / "extracted_composite_logs"
CURVES = {  # output name -> (candidate LIS mnemonics best first, unit)
    "density_rhob": (["HRHO", "RHOB"], "g/cm3"),
    "density_correction_drho": (["HDRH", "DRHO"], "g/cm3"),
    "caliper": (["HCAL", "CALI"], "in"),
    "sonic_dt": (["HDT", "DT"], "us/ft"),
    "resistivity_deep": (["HRD", "ILD", "LLD"], "ohm.m"),
    "resistivity_medium": (["HRM", "LLS", "ILM"], "ohm.m"),
    "resistivity_shallow": (["HRS", "SFL", "SFLU", "MSFL"], "ohm.m"),
}


def merge_curve(master, sets, candidates):
    """Fill a curve on the master MD grid from candidate mnemonics (best first); also returns the source per sample."""
    values = np.full(master.shape, np.nan)
    source = np.full(master.shape, "", dtype=object)
    for mn in candidates:
        for s in sets:
            if mn in s:
                new = logs._onto(master, s["DEPT"], s[mn])
                fill = np.isnan(values) & ~np.isnan(new)
                values[fill], source[fill] = new[fill], mn
    return values, source


def runs(mask):
    """[(first, last)] index pairs of consecutive True values."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def intervals(mask, tvd, value=None, min_len=1.0, merge_gap=2.0):
    """Merge flagged samples into TVD MSL intervals [{top, base, thickness, max}] (>= min_len m, gaps < merge_gap m merged)."""
    merged = []
    for a, b in runs(mask):
        if merged and tvd[a] - merged[-1][1] < merge_gap:
            merged[-1][1] = tvd[b]
            merged[-1][2] = max(merged[-1][2], np.nanmax(np.abs(value[a:b + 1])) if value is not None else 0)
        else:
            merged.append([tvd[a], tvd[b], np.nanmax(np.abs(value[a:b + 1])) if value is not None else 0])
    return [{"top_tvd_msl": round(float(t), 1), "base_tvd_msl": round(float(b), 1), "thickness_m": round(float(b - t), 1),
             "max_abs_value": round(float(v), 3)} for t, b, v in merged if b - t >= min_len]


def describe(ivs, n=4, unit=None):
    """Largest intervals as text; `unit` None omits the maximum value."""
    top = sorted(ivs, key=lambda i: -i["thickness_m"])[:n]
    mx = (lambda i: f" (max {i['max_abs_value']:.2f}{unit})") if unit is not None else (lambda i: "")
    return "; ".join(f"{i['top_tvd_msl']:.0f}-{i['base_tvd_msl']:.0f} m{mx(i)}" for i in top)


def pct(x):
    return round(100 * float(x), 1)


def resolution_report(df, sets, sources, survey_obj):
    """Sampling and source changes: native MD step, TVD step, curve sets, source mnemonic changes and coverage."""
    md, tvd = df.md_rkb.to_numpy(), df.tvd_msl.to_numpy()
    step = np.diff(md)
    nominal = 0.1524  # 0.5 ft
    breaks = np.where(np.abs(step - nominal) > 0.002)[0]
    tvd_step = np.diff(tvd)
    curves = {}
    for name, (_, unit) in CURVES.items():
        x, src = df[name].to_numpy(), sources[name]
        ok = ~np.isnan(x)
        entry = {"unit": unit, "valid_pct": pct(ok.mean()), "md_range_rkb": None, "sources": [], "gaps_gt_20m_md": []}
        if ok.any():
            entry["md_range_rkb"] = [round(float(md[ok].min()), 1), round(float(md[ok].max()), 1)]
            for mn in dict.fromkeys(src[ok]):  # LIS mnemonics (best first) that fill this curve; H* = edited hybrid
                sel = np.where(ok & (src == mn))[0]
                entry["sources"].append({"mnemonic": mn, "md_from": round(float(md[sel[0]]), 1),
                                         "md_to": round(float(md[sel[-1]]), 1), "samples": int(len(sel))})
            first, last = np.where(ok)[0][[0, -1]]
            for a, b in runs(~ok[first:last + 1]):
                if md[first + b] - md[first + a] > 20:
                    entry["gaps_gt_20m_md"].append([round(float(md[first + a]), 1), round(float(md[first + b]), 1)])
            both = ok[1:] & ok[:-1]
            entry["repeated_value_pct"] = pct((np.diff(x)[both] == 0).mean()) if both.any() else None
        curves[name] = entry
    return {
        "md_sampling_m": {"median": round(float(np.median(step)), 4), "nominal": nominal, "nominal_in_ft": 0.5,
                          "samples": int(len(md)), "breaks_gt_0.002m": int(len(breaks)),
                          "note": "uniform 0.5 ft sampling; deviations of a few 1e-4 m are float32 rounding of the depth channel"},
        "tvd_sampling_m": {"median": round(float(np.median(tvd_step)), 4), "min": round(float(tvd_step.min()), 4),
                           "max": round(float(tvd_step.max()), 4),
                           "note": "TVD spacing = MD spacing x cos(inclination); it shrinks in the deviated sections"},
        "survey": {"source": survey_obj.source, "stations": int(len(survey_obj.stations)),
                   "median_station_spacing_m": round(float(np.median(np.diff(survey_obj.stations[:, 0]))), 1)
                   if len(survey_obj.stations) > 1 else None,
                   "note": "TVD is interpolated (minimum curvature) between stations, so its true resolution is the station spacing"},
        "curve_sets": [{"samples": int(len(s["DEPT"])), "md_from": round(float(np.nanmin(s["DEPT"])), 1),
                        "md_to": round(float(np.nanmax(s["DEPT"])), 1),
                        "mnemonics": [k for k in s if k != "DEPT"]} for s in sets],
        "curves": curves,
    }


def qc_for_well(df, bit_known, surv, shoe_md):
    """QC intervals and issues from caliper, density correction, sonic and resistivity flags (native resolution)."""
    tvd = df.tvd_msl.to_numpy()
    op = ~df.q_casing.to_numpy()
    rho = df.density_rhob.notna().to_numpy()
    issues, detail = [], {}

    def add(name, desc):
        issues.append({"issue": {"name": name, "description": desc}})

    if not rho.any():
        add("No density log", "Density (RHOB) and density correction (DRHO) are not recorded in the composite log; "
            "density-based QC and overburden calculations are not possible for this well.")
    else:
        rho_op = rho & op
        n = max(int(rho_op.sum()), 1)
        over = (df.caliper - df.bit_size_in).to_numpy()
        washout = df.q_washout.to_numpy() & rho_op
        drho_bad = df.q_drho_bad.to_numpy() & rho_op
        detail["washout_caliper_gt_bit_plus_1.5in"] = intervals(washout, tvd, over)
        detail["density_correction_abs_gt_0.1"] = intervals(drho_bad, tvd, df.density_correction_drho.to_numpy())
        if df.caliper.notna().any() and bit_known:
            add("Enlarged hole (caliper)", f"{pct(washout.sum() / n)}% of open-hole density samples have caliper > bit size + "
                f"{normalize.WASHOUT_IN} in (RHOB unreliable). {len(detail['washout_caliper_gt_bit_plus_1.5in'])} intervals "
                f">= 1 m; largest (TVD MSL): {describe(detail['washout_caliper_gt_bit_plus_1.5in'], unit=' in over bit') or 'none'}. "
                "Bit size comes from the Factpages hole-section table. Flagged samples are nulled in density_rhob_qc.")
        if df.density_correction_drho.notna().any():
            both = (washout & drho_bad).sum() / max(int(drho_bad.sum()), 1)
            add("Large density correction", f"{pct(drho_bad.sum() / n)}% of open-hole density samples have |DRHO| > "
                f"{normalize.DRHO_MAX} g/cm3 (poor pad contact / mudcake); {pct(both)}% of them coincide with caliper "
                f"washouts. Largest (TVD MSL): {describe(detail['density_correction_abs_gt_0.1'], unit=' g/cm3') or 'none'}. "
                "Flagged samples are nulled in density_rhob_qc.")
        out_rng = ((df.density_rhob < normalize.RHOB_RANGE[0]) | (df.density_rhob > normalize.RHOB_RANGE[1])).to_numpy() & rho_op
        if out_rng.any():
            add("Density out of physical range", f"{int(out_rng.sum())} samples outside "
                f"{normalize.RHOB_RANGE[0]}-{normalize.RHOB_RANGE[1]} g/cm3; removed from density_rhob_qc.")
        if not df.density_correction_drho.notna().any():
            add("No density correction curve", "DRHO is not available, so density quality can only be judged from the caliper.")
        else:
            no_corr = rho_op & df.density_correction_drho.isna().to_numpy()
            ivs = intervals(no_corr, tvd, min_len=20.0)
            if ivs:
                detail["density_without_drho"] = ivs
                add("Density without correction curve", f"RHOB is present but DRHO is missing over {pct(no_corr.sum() / n)}% of "
                    f"the open-hole density samples (TVD MSL: {describe(ivs)}); density quality there rests on the caliper only.")
    cal = df.caliper.notna().to_numpy()
    if not cal.any():
        add("No caliper", "No caliper curve in the composite log; hole condition (washouts) cannot be assessed, so sonic and "
            "density carry higher uncertainty everywhere.")
    else:
        miss = ~cal & op & (df.density_rhob.notna() | df.sonic_dt.notna()).to_numpy()
        if miss.mean() > 0.05:
            ivs = intervals(miss, tvd, min_len=20.0)
            detail["caliper_missing_while_logs_present"] = ivs
            add("Caliper incomplete", f"No caliper over {pct(miss.mean())}% of the open-hole logged samples (TVD MSL: "
                f"{describe(ivs) or 'scattered'}). Hole condition is unknown there.")
        if not bit_known:
            add("Bit size unknown", "No hole size information from Factpages; enlarged hole cannot be quantified.")
    dt = df.sonic_dt.notna().to_numpy()
    if dt.any():
        dt_op = dt & op
        n_dt = max(int(dt_op.sum()), 1)
        sp, rng_, flat = (df[c].to_numpy() & dt_op for c in ("q_dt_spike", "q_dt_range", "q_dt_flat"))
        detail["sonic_spikes"] = intervals(sp, tvd, df.sonic_dt.to_numpy(), min_len=0.0)
        detail["sonic_flat_or_steel_arrival"] = intervals(flat, tvd, df.sonic_dt.to_numpy())
        if sp.any() or rng_.any() or flat.any():
            add("Sonic cycle skips / out-of-range / flat-line", f"{int(sp.sum())} spike samples (cycle skips), {int(rng_.sum())} "
                f"outside {normalize.DT_RANGE[0]:.0f}-{normalize.DT_RANGE[1]:.0f} us/ft and {int(flat.sum())} flat-line or steel "
                f"arrival samples ({pct((sp | rng_ | flat).sum() / n_dt)}% of open-hole sonic); removed from sonic_dt_qc. "
                f"Flat/steel intervals (TVD MSL): {describe(detail['sonic_flat_or_steel_arrival']) or 'none'}.")
        sw = df.q_severe_washout.to_numpy() & dt_op
        if sw.any():
            detail["sonic_in_severe_washout"] = intervals(sw, tvd, (df.caliper - df.bit_size_in).to_numpy())
            add("Sonic in severely enlarged hole", f"{pct(sw.sum() / n_dt)}% of open-hole sonic samples have caliper > bit + "
                f"{normalize.SEVERE_WASHOUT_IN} in (sonic travel time unreliable); removed from sonic_dt_qc.")
    else:
        add("No sonic log", "Sonic (DT) is not recorded in the composite log.")
    rs = df.resistivity_deep.notna().to_numpy()
    if rs.any():
        rf = df.q_res_flat.to_numpy() & rs & op
        if rf.any():
            detail["resistivity_flat_line"] = intervals(rf, tvd)
            add("Resistivity flat-line", f"{int(rf.sum())} samples are straight-line (interpolated / non-responding) deep "
                f"resistivity; removed from resistivity_*_qc. Intervals (TVD MSL): {describe(detail['resistivity_flat_line']) or 'short'}.")
        first = df.md_rkb[rs].min()
        if first > df.md_rkb.min() + 100:
            add("Resistivity starts deep", f"Deep resistivity is only available below {first:.0f} m MD "
                f"({df.tvd_msl[rs].min():.0f} m TVD MSL); the shallow section has no resistivity.")
    else:
        add("No resistivity log", "No deep resistivity curve in the composite log.")
    cased = df.q_casing.to_numpy() & (df.density_rhob.notna() | df.sonic_dt.notna() | rs).to_numpy()
    if cased.any():
        add("Data in casing / above seabed", f"{int(cased.sum())} samples lie above the first casing shoe "
            f"({shoe_md:.0f} m MD) or seabed; they are not formation measurements and are masked in the *_qc curves.")
    if surv.assumed_vertical:
        add("No deviation survey", "TVD = MD (well treated as vertical): no parseable survey in WELL_PATH.")
    else:
        deepest = float(df.md_rkb[(df.sonic_dt.notna() | df.density_rhob.notna() | rs).to_numpy()].max())
        if deepest > surv.last_station_md + 1:
            how = "anchored to the re-entry TD" if surv.anchor else "extrapolated holding the last inclination"
            add("Survey does not cover the logged interval", f"Logs reach {deepest:.0f} m MD but the survey ends at "
                f"{surv.last_station_md:.0f} m MD; TVD below is {how}.")
    return issues, detail


def tops_records(info, surv):
    rows = []
    seen = set()
    for t in info["tops"]:
        tvd_rkb = float(surv.tvd_rkb(t["md_rkb"]))
        rows.append({"unit": t["unit"], "level": tops.level(t["unit"]), "md_rkb": t["md_rkb"],
                     "tvd_rkb": round(tvd_rkb, 1), "tvd_msl": round(tvd_rkb - surv.kb, 1),
                     "first_occurrence": t["unit"] not in seen})
        seen.add(t["unit"])
    return rows


def strat_columns(tops_rows, base):
    """[(top, bottom, name)] for groups and formations (first occurrences only), the last unit ending at `base`."""
    out = {}
    for level in ("GROUP", "FORMATION"):
        rows = sorted((r for r in tops_rows if r["level"] == level and r["first_occurrence"]), key=lambda r: r["tvd_msl"])
        out[level] = [(r["tvd_msl"], rows[i + 1]["tvd_msl"] if i + 1 < len(rows) else base, r["unit"])
                      for i, r in enumerate(rows)]
    return out


def plot_well(well, df, wd, tops_rows, detail, out_png):
    tvd = df.tvd_msl.to_numpy()
    ymin = float(np.nanmin(tvd[df[list(CURVES)].notna().any(axis=1)]))
    ymax = float(np.nanmax(tvd))
    ymin = max(ymin, float(wd or 0.0))  # nothing above the seabed is formation
    cols = strat_columns(tops_rows, ymax)
    fig, ax = plt.subplots(1, 7, figsize=(17, 13), sharey=True,
                           gridspec_kw={"width_ratios": [0.55, 0.9, 1.1, 1, 1, 1, 1]})
    cmap = plt.cm.tab20.colors
    for a, level, title in ((ax[0], "GROUP", "Group"), (ax[1], "FORMATION", "Formation")):
        for i, (t, b, name) in enumerate(cols[level]):
            if b < ymin or t > ymax:
                continue
            a.axhspan(t, b, color=cmap[(i * 2 + (level == "FORMATION")) % 20], alpha=.55)
            a.text(.5, (max(t, ymin) + min(b, ymax)) / 2, name.replace(" GP", "").replace(" FM", ""), ha="center", va="center",
                   fontsize=7, rotation=90 if level == "GROUP" and (min(b, ymax) - max(t, ymin)) > 60 else 0, clip_on=True)
        a.set(xticks=[], xlim=(0, 1), title=title)
    spec = [(ax[2], "resistivity_deep", "Resistivity (ohm.m)", "tab:red", (0.2, 2000), "log"),
            (ax[3], "sonic_dt", "Sonic DT (us/ft)", "tab:blue", (40, 200), None),
            (ax[4], "density_rhob", "Density RHOB (g/cm3)", "tab:green", (1.6, 3.0), None)]
    for a, k, title, color, xl, scale in spec:
        a.plot(df[k], tvd, color="lightgray", lw=.5, label="raw")
        a.plot(df[k + "_qc"], tvd, color=color, lw=.7, label="QC")
        if k == "resistivity_deep":
            for k2, c2 in (("resistivity_medium_qc", "tab:orange"), ("resistivity_shallow_qc", "tab:purple")):
                a.plot(df[k2], tvd, color=c2, lw=.5, alpha=.7, label=k2.split("_")[1])
        a.set(title=title, xlim=xl)
        if scale:
            a.set_xscale(scale)
        if not df[k].notna().any():
            a.text(.5, .5, "no data", transform=a.transAxes, ha="center", color="gray")
        a.legend(fontsize=6, loc="lower right")
    ax[5].plot(df.caliper, tvd, color="k", lw=.6, label="caliper")
    ax[5].plot(df.bit_size_in, tvd, color="tab:orange", lw=1, ls="--", label="bit size")
    ax[5].set(title="Caliper (in)", xlim=(6, 26))
    ax[6].plot(df.density_correction_drho, tvd, color="tab:brown", lw=.6)
    ax[6].axvline(normalize.DRHO_MAX, c="r", lw=.6, ls=":")
    ax[6].axvline(-normalize.DRHO_MAX, c="r", lw=.6, ls=":")
    ax[6].set(title="DRHO (g/cm3)", xlim=(-0.3, 0.3))
    for a in (ax[5], ax[6]):
        if not df.caliper.notna().any() and a is ax[5] or not df.density_correction_drho.notna().any() and a is ax[6]:
            a.text(.5, .5, "no data", transform=a.transAxes, ha="center", color="gray")
    ax[5].legend(fontsize=6, loc="lower right")
    for key, color in (("washout_caliper_gt_bit_plus_1.5in", "red"), ("density_correction_abs_gt_0.1", "orange")):
        for iv in detail.get(key, []):
            for a in ax[2:]:
                a.axhspan(iv["top_tvd_msl"], iv["base_tvd_msl"], color=color, alpha=.18, lw=0)
    for r in tops_rows:
        if r["first_occurrence"] and ymin <= r["tvd_msl"] <= ymax:
            grp = r["level"] == "GROUP"
            for a in ax[2:]:
                a.axhline(r["tvd_msl"], color="k", lw=.9 if grp else .4, ls="-" if grp else ":", alpha=.8 if grp else .6)
    for a in ax:
        a.grid(alpha=.25)
    ax[0].set_ylim(ymax + 5, ymin - 5)
    ax[0].set_ylabel("TVD MSL (m)")
    fig.suptitle(f"NO {well}: composite logs on TVD MSL with Factpages lithostratigraphy "
                 f"(red band = caliper washout, orange = |DRHO| > {normalize.DRHO_MAX})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def no_log_note(well):
    reps = config.find_files(well, "WELL_LOG", "*.REP")
    text = " ".join(" ".join(p.read_text(errors="ignore").split()) for p in reps)
    if "No logs run" in text:
        return "The consolidation report (.REP) states: 'No logs run in this well - no data available.'"
    return "The WELL_LOG folder holds no digital LIS (.LTI) composite log" + (" (only .QC/.REP reports)." if reps else ".")


def process_well(well):
    info = tops.well_info(well)
    surv = survey.load_survey(well, info["meta"]["kb_m"], info["anchor"])
    wd = info["meta"]["water_depth_m"]
    tops_rows = tops_records(info, surv)
    name = config.safe(well)
    base = {"well": well, "depth_reference": "TVD MSL (m) from minimum curvature; md_rkb = measured depth below RKB",
            "kb_above_msl_m": info["meta"]["kb_m"], "water_depth_m": wd, "survey_source": surv.source,
            "tops_source": f"Sodir Factpages wellbore {config.NPDID[well]}"
                           + (f" + re-entry {well} R" if info["reentry"] else ""), "tops": tops_rows}
    data, report = logs.load_well_logs(well)
    if data is None:
        issues = [{"issue": {"name": "No digital composite log", "description": no_log_note(well)
                             + " No TVD/density/sonic/resistivity curves can be extracted; only tops are reported."}}]
        (OUT / f"{name}_composite_logs.json").write_text(json.dumps({**base, "curves": None}, indent=1), encoding="utf-8")
        (OUT / f"{name}_qc_issues.json").write_text(json.dumps(issues, indent=2), encoding="utf-8")
        print(f"{well}: no digital logs")
        return {"well": well, "has_logs": False}

    file = config.find_files(well, "WELL_LOG", "*.LTI")[0]
    sets = logs.read_curve_sets(file)
    master = max(sets, key=lambda s: np.nanmax(s["DEPT"]) - np.nanmin(s["DEPT"]))["DEPT"]
    df = pd.DataFrame({"md_rkb": master})
    sources = {}
    for k, (cands, _) in CURVES.items():
        df[k], sources[k] = merge_curve(master, sets, cands)
    df["tvd_msl"] = surv.tvd_msl(master)
    df["inclination_deg"] = surv.inclination_deg(master)

    # QC through the shared native-resolution routine, fed with the merged curves
    std = {"MD": master, "GR": np.full(master.shape, np.nan), "SP": np.full(master.shape, np.nan),
           "NPHI": np.full(master.shape, np.nan), "RHOB": df.density_rhob.to_numpy(), "DRHO": df.density_correction_drho.to_numpy(),
           "CALI": df.caliper.to_numpy(), "DT": df.sonic_dt.to_numpy(), "RES_DEEP": df.resistivity_deep.to_numpy(),
           "RES_MED": df.resistivity_medium.to_numpy(), "RES_SHAL": df.resistivity_shallow.to_numpy()}
    hole = sodir.hole_sizes(info["casing"])
    shoes = [c["casing_md"] for c in info["casing"] if c["casing_md"]]
    shoe = min(shoes) if shoes else 0.0
    q = normalize.native_qc(std, surv, wd, hole, shoe)
    for c in [c for c in q.columns if c.startswith("q_")]:
        df[c] = q[c].to_numpy()
    df["bit_size_in"] = normalize.bit_size(master, hole)
    df["density_rhob_qc"] = q.RHOB_C.to_numpy()
    df["sonic_dt_qc"] = q.DT_C.to_numpy()
    for k, qk in (("deep", "RES_DEEP_C"), ("medium", "RES_MED_C"), ("shallow", "RES_SHAL_C")):
        df[f"resistivity_{k}_qc"] = q[qk].to_numpy()

    # drop the unlogged part above/below the data so the JSON only holds measured samples
    idx = np.where(df[list(CURVES)].notna().any(axis=1))[0]
    lo, hi = idx.min(), idx.max() + 1
    df = df.iloc[lo:hi].reset_index(drop=True)
    sources = {k: v[lo:hi] for k, v in sources.items()}
    res = resolution_report(df, sets, sources, surv)
    res["file"] = file.name
    issues, detail =     qc_for_well(df, bool(hole), surv, shoe)
    out_cols = ["md_rkb", "tvd_msl", "inclination_deg"] + list(CURVES) + ["bit_size_in", "density_rhob_qc", "sonic_dt_qc",
                                                                         "resistivity_deep_qc", "resistivity_medium_qc",
                                                                         "resistivity_shallow_qc"]
    curves = {c: [None if np.isnan(v) else round(float(v), 4) for v in df[c]] for c in out_cols}
    doc = {**base, "source_file": file.name,
           "units": {"md_rkb": "m", "tvd_msl": "m", **{k: u for k, (_, u) in CURVES.items()}, "bit_size_in": "in"},
           "notes": "Curves are the raw merged values (LIS hybrid H* curves first); *_qc curves have QC-flagged samples set to null. "
                    "null = no data / LIS null value.",
           "resolution": res, "qc_intervals_tvd_msl": detail, "qc_issues": issues, "curves": curves}
    (OUT / f"{name}_composite_logs.json").write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    (OUT / f"{name}_qc_issues.json").write_text(json.dumps(issues, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_well(well, df, wd, tops_rows, detail, OUT / f"{name}_logs.png")
    print(f"{well}: {len(df)} samples, TVD MSL {df.tvd_msl.min():.0f}-{df.tvd_msl.max():.0f} m, {len(issues)} issues, "
          f"{len(tops_rows)} tops")
    return {"well": well, "has_logs": True, **res}


def main():
    OUT.mkdir(exist_ok=True)
    summary = [process_well(w) for w in config.MAIN_WELLS]
    (OUT / "resolution_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("outputs in", OUT)


if __name__ == "__main__":
    main()
