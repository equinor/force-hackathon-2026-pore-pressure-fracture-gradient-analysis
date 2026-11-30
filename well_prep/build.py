"""Build the normalised offset-well dataset: common TVD MSL grid, harmonised tops, pressure calibration.

Usage: python -m well_prep.build [--refresh-sodir]
Outputs (data/derived/): well_meta.csv, tops.csv, tops_harmonised.csv, logs/<well>.csv, calibration.csv,
qc_issues.json, resolution.json, correlation_tvdmsl.png, correlation_flattened.png
"""
import json
import sys

import pandas as pd

from . import config, logs, normalize, plots, pressure, sodir, survey, tops


def _pct(x):
    return round(100 * float(x), 1)


def qc_issues(well, df, native, survey_obj, curve_report):
    """Issues in the {issue: {name, description}} format, computed from the native-resolution data."""
    out = []

    def add(name, desc):
        out.append({"issue": {"name": name, "description": desc}})

    op = native[~native.q_casing]
    cov = {r["curve"]: r for r in curve_report if "curve" in r}
    if cov["RHOB"]["md_min"] is None:
        add("No density log", "RHOB/DRHO are not recorded; density-based overburden and density QC are impossible "
            "for this well (use offset-well density or a sonic-derived estimate).")
    else:
        rho_ok = op.RHOB.notna()
        add("Density QC (caliper + DRHO)", f"{_pct(op.q_washout[rho_ok].mean())}% of density samples have caliper > bit + "
            f"{normalize.WASHOUT_IN} in and {_pct(op.q_drho_bad[rho_ok].mean())}% have |DRHO| > {normalize.DRHO_MAX} g/cm3; "
            "they are removed from RHOB_C.")
    if op.CALI.isna().mean() > 0.2:
        c = cov["CALI"]
        have = 100 - _pct(op.CALI.isna().mean())
        if c["md_min"] is None:
            add("No caliper", "No caliper curve in the LIS file; hole condition cannot be assessed.")
        else:
            add("Caliper incomplete", f"Caliper exists only at {c['md_min']:.0f}-{c['md_max']:.0f} m MD "
                f"({have:.1f}% of open-hole samples). Hole condition is unknown elsewhere, so sonic/density there "
                "carry higher uncertainty.")
    n_sp = int(op.q_dt_spike.sum())
    n_rng = int(op.q_dt_range.sum())
    n_flat = int(op.q_dt_flat.sum())
    if n_sp or n_rng or n_flat:
        add("Sonic spikes / out-of-range / flat-line", f"{n_sp} native samples flagged as spikes (cycle skips), {n_rng} "
            f"outside {normalize.DT_RANGE[0]:.0f}-{normalize.DT_RANGE[1]:.0f} us/ft and {n_flat} as straight-line or "
            "steel-arrival (casing) data; removed from DT_C.")
    n_rflat = int(op.q_res_flat.sum())
    if n_rflat:
        add("Resistivity flat-line", f"{n_rflat} native samples are interpolated/non-responding straight lines "
            "(e.g. cased interval); removed from RES_*_C.")
    cased_dt = native.DT.notna() & native.q_casing
    if cased_dt.any():
        add("Data in casing / above seabed", f"{int(cased_dt.sum())} sonic samples lie inside conductor casing or above "
            "the seabed and are masked.")
    if survey_obj.assumed_vertical:
        add("No deviation survey", "Well treated as vertical (TVD = MD); max inclination from Sodir is small.")
    else:
        deepest = float(native.md_rkb[native.GR.notna()].max())
        if deepest > survey_obj.last_station_md + 1:
            how = "anchored to the re-entry TD" if survey_obj.anchor else "inclination held constant"
            add("Survey coverage", f"Logs reach {deepest:.0f} m MD but the survey ends at "
                f"{survey_obj.last_station_md:.0f} m MD; TVD below is {how}.")
    sh = df.shale.mean()
    add("Shale selection", f"{_pct(sh)}% of the 1 m grid is flagged shale (Vsh >= 0.5 from GR percentiles, "
        "excluding chalk). Cutoffs are per well and should be calibrated against cuttings/lithology.")
    return out


def main(refresh=False):
    out = config.DERIVED
    (out / "logs").mkdir(parents=True, exist_ok=True)
    if refresh:
        for w in config.NPDID:
            sodir.fetch_well(w, refresh=True)

    infos = {w: tops.well_info(w) for w in config.MAIN_WELLS}
    surveys = {w: survey.load_survey(w, i["meta"]["kb_m"], i["anchor"]) for w, i in infos.items()}

    meta = pd.DataFrame([{"well": w, **i["meta"], "survey_source": surveys[w].source,
                          "survey_last_md": surveys[w].last_station_md, "reentry": i["reentry"]}
                         for w, i in infos.items()])
    meta.to_csv(out / "well_meta.csv", index=False)

    tops_df = tops.tops_table(infos, surveys)
    harm, order = tops.harmonise(tops_df)
    tops_df.to_csv(out / "tops.csv", index=False)
    harm.to_csv(out / "tops_harmonised.csv", index=False)

    grids, natives, reports, resolution, issues = {}, {}, {}, {}, {}
    for w in config.LOG_WELLS:
        info, sv = infos[w], surveys[w]
        data, report = logs.load_well_logs(w)
        shoes = [c["casing_md"] for c in info["casing"] if c["casing_md"]]
        native = normalize.native_qc(data, sv, info["meta"]["water_depth_m"], sodir.hole_sizes(info["casing"]),
                                     min(shoes) if shoes else None)
        grid = normalize.to_grid(native, sv, info["meta"]["water_depth_m"])
        grid["zone"], grid["group"], grid["zone_frac"] = tops.assign_zones(grid.tvd_msl.to_numpy(),
                                                                          harm[harm.well == w])
        grid.insert(0, "well", w)
        grids[w], natives[w], reports[w] = grid, native, report
        st = sv.stations
        resolution[w] = {"native_step_m": report[-1]["median_step_m"], "native_samples": report[-1]["samples"],
                         "grid_step_m": config.GRID_STEP_M, "survey_stations": len(st),
                         "survey_median_station_spacing_m": round(float(pd.Series(st[:, 0]).diff().median()), 1),
                         "curves": [r for r in report if "curve" in r]}

    gr_shifts = normalize.normalise_gr(grids)
    (out / "gr_normalisation.json").write_text(json.dumps(gr_shifts, indent=2), encoding="utf-8")
    for w, grid in grids.items():
        normalize.add_shale_flag(grid, grid.zone)
        grid.to_csv(out / "logs" / f"{config.safe(w)}.csv", index=False, float_format="%.4g")
        issues[w] = qc_issues(w, grid, natives[w], surveys[w], reports[w])
        print(f"{w}: grid {len(grid)} x 1 m, TVD MSL {grid.tvd_msl.min():.0f}-{grid.tvd_msl.max():.0f}, "
              f"shale {grid.shale.mean():.0%}, survey {surveys[w].source}")

    cal = []
    for w, info in infos.items():
        c = pressure.load_calibration(w, surveys[w], info["meta"]["kb_m"])
        if c.empty or "LOT" not in set(c.kind):
            c = pd.concat([c, pressure.sodir_calibration(info, w, surveys[w], info["meta"]["kb_m"])])
        cal.append(c)
    calib = pd.concat(cal, ignore_index=True)
    calib.to_csv(out / "calibration.csv", index=False)
    (out / "qc_issues.json").write_text(json.dumps(issues, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "resolution.json").write_text(json.dumps(resolution, indent=2), encoding="utf-8")
    print("calibration points:", calib.groupby(["well", "kind"]).size().unstack(fill_value=0).to_string())

    counts = harm[harm.well.isin(grids)].groupby("unit").well.nunique()
    ref = "BALDER FM" if counts.get("BALDER FM", 0) >= 3 else counts.idxmax()
    plots.correlation(grids, harm, calib, out / "correlation_tvdmsl.png", None,
                      "Offset wells on a common depth axis: TVD MSL (1 m grid, QC'd curves)")
    plots.correlation(grids, harm, calib, out / "correlation_flattened.png", ref,
                      f"Offset wells flattened on top {ref} (display only; trends are fitted in TVD MSL / TVD BML)")
    print("harmonised units:", order)
    print("outputs in", out)


if __name__ == "__main__":
    main(refresh="--refresh-sodir" in sys.argv)
