"""Log QC at native resolution and resampling to a common TVD MSL grid."""
import numpy as np
import pandas as pd

from . import config

WASHOUT_IN = 1.5          # caliper above bit size: density/neutron unreliable
SEVERE_WASHOUT_IN = 3.0   # sonic also unreliable
DRHO_MAX = 0.10           # g/cm3
DT_RANGE = (40.0, 240.0)  # us/ft
RHOB_RANGE = (1.4, 3.1)   # g/cm3
RES_RANGE = (0.05, 5000.0)
SPIKE_WINDOW = 41         # native samples (~6 m)
EXCLUDE_ZONES = {"EKOFISK FM", "TOR FM", "HOD FM"}  # chalk: not representative for a shale compaction trend
STEEL_DT = (54.0, 62.0)   # us/ft: sonic arrival through steel casing
SHALLOW_TVD, SHALLOW_DT_MIN = 1000.0, 62.0  # TVD MSL above which DT below this is not a formation response


def bit_size(md, hole_steps):
    """Bit diameter (in) at each MD from [(hole bottom MD, diameter)]; the last size is held below the table."""
    out = np.full(md.shape, np.nan)
    if not hole_steps:
        return out
    lo = -np.inf
    for hi, size in hole_steps:
        out[(md > lo) & (md <= hi)] = size
        lo = hi
    out[md > lo] = hole_steps[-1][1]
    return out


def hampel_spikes(x, window=SPIKE_WINDOW, n_sigma=4.0, min_abs=15.0):
    s = pd.Series(x)
    med = s.rolling(window, center=True, min_periods=window // 4).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=window // 4).median()
    return ((s - med).abs() > np.maximum(min_abs, n_sigma * 1.4826 * mad)).to_numpy() & ~np.isnan(x)


def flat_runs(x, window=21, tol=0.02, log=False):
    """True where the curve is a straight line (|2nd difference| < tol over `window` samples): interpolated,
    edited or non-responding data rather than a measurement."""
    v = np.log10(np.where(x > 0, x, np.nan)) if log else np.asarray(x, dtype=float)
    d2 = np.full(v.shape, np.nan)
    d2[1:-1] = np.abs(v[2:] - 2 * v[1:-1] + v[:-2])
    flat = (pd.Series(d2).rolling(window, center=True).max() < tol).to_numpy()
    return pd.Series(flat).rolling(window, center=True, min_periods=1).max().astype(bool).to_numpy() & ~np.isnan(v)


def steel_arrival(dt, window=41):
    """Sonic reading the casing (~57 us/ft) with almost no variation."""
    s = pd.Series(dt)
    rng = s.rolling(window, center=True, min_periods=window // 2).max() - s.rolling(
        window, center=True, min_periods=window // 2).min()
    return ((s > STEEL_DT[0]) & (s < STEEL_DT[1]) & (rng < 4.0)).to_numpy()


def native_qc(logs, survey, water_depth, hole_steps, first_casing_md):
    """Native-resolution frame with MD, TVD, raw/clean curves and boolean QC flags."""
    md = logs["MD"]
    df = pd.DataFrame({"md_rkb": md})
    df["tvd_msl"] = survey.tvd_msl(md)
    df["inc_deg"] = survey.inclination_deg(md)
    for k in ["GR", "DT", "RES_DEEP", "RES_MED", "RES_SHAL", "RHOB", "DRHO", "NPHI", "CALI", "SP"]:
        df[k] = logs[k]

    bit = bit_size(md, hole_steps)
    seabed_md = survey.kb + water_depth if water_depth else 0.0
    df["q_casing"] = (md < (first_casing_md or 0.0) + 1.0) | (md < seabed_md)
    df["q_no_caliper"] = df.CALI.isna()
    over = df.CALI - bit
    df["q_washout"] = (over > WASHOUT_IN).fillna(False)
    df["q_severe_washout"] = (over > SEVERE_WASHOUT_IN).fillna(False)
    df["q_drho_bad"] = (df.DRHO.abs() > DRHO_MAX).fillna(False)
    dt = df.DT.to_numpy()
    shallow_floor = np.where(df.tvd_msl.to_numpy() < SHALLOW_TVD, SHALLOW_DT_MIN, DT_RANGE[0])  # no chalk/steel-like DT in loose sediments
    df["q_dt_range"] = ((dt < shallow_floor) | (dt > DT_RANGE[1])) & ~np.isnan(dt)
    df["q_dt_spike"] = hampel_spikes(dt)
    df["q_dt_flat"] = flat_runs(dt, tol=0.02) | steel_arrival(dt)
    df["q_res_flat"] = flat_runs(df.RES_DEEP.to_numpy(), tol=2e-4, log=True)

    cased = df.q_casing
    df["DT_C"] = df.DT.where(~(cased | df.q_dt_range | df.q_dt_spike | df.q_dt_flat | df.q_severe_washout))
    rho_bad = cased | df.q_washout | df.q_drho_bad | (df.RHOB < RHOB_RANGE[0]) | (df.RHOB > RHOB_RANGE[1])
    df["RHOB_C"] = df.RHOB.where(~rho_bad)
    for k in ["RES_DEEP", "RES_MED", "RES_SHAL"]:
        df[k + "_C"] = df[k].where(~cased & ~df.q_res_flat & (df[k] > RES_RANGE[0]) & (df[k] < RES_RANGE[1]))
    df["GR_C"] = df.GR.where(~cased)
    return df


def _geomean(s):
    s = s.dropna()
    return float(np.exp(np.log(s).mean())) if len(s) else np.nan


def to_grid(df, survey, water_depth, step=config.GRID_STEP_M):
    """Block-average the native frame into `step` m bins of TVD MSL (resistivity in log space)."""
    b = np.floor(df.tvd_msl / step).astype(int)
    g = df.groupby(b)
    cols_mean = ["md_rkb", "inc_deg", "GR_C", "DT_C", "RHOB_C", "NPHI", "CALI", "SP", "DRHO", "DT", "RHOB", "GR"]
    out = g[cols_mean].mean()
    for k in ["RES_DEEP", "RES_MED", "RES_SHAL"]:
        out[k + "_C"] = g[k + "_C"].apply(_geomean)
    for q in [c for c in df.columns if c.startswith("q_")]:
        out["f" + q[1:]] = g[q].mean().round(3)
    out["n_native"] = g.size()
    out.insert(0, "tvd_msl", (out.index.to_numpy() + 0.5) * step)
    out.insert(1, "tvd_bml", out.tvd_msl - (water_depth or 0.0))
    return out.reset_index(drop=True).rename(columns={"md_rkb": "md_rkb"})


def normalise_gr(grids, min_wells=4, min_samples=50, max_shift=25.0, min_coverage=0.7):
    """Add GR_N: per well and stratigraphic group, shift GR_C so its median equals the cross-well median of that group.
    Only groups penetrated (>= min_coverage x the median thickness) in >= min_wells wells are used, so partial
    penetrations and thin deep groups are left alone. Removes tool/run offsets (e.g. 30/7-7 reads ~20 gAPI lower below
    the chalk) so one shale cutoff can be used; assumes similar shale GR across the block. Returns the shifts."""
    n, med = {}, {}
    for w, g in grids.items():
        for grp, s in g.groupby("group").GR_C:
            s = s.dropna()
            if grp != "ABOVE" and len(s) >= min_samples:
                n[(w, grp)], med[(w, grp)] = len(s), float(s.median())
    ref, usable = {}, {}
    for grp in {k[1] for k in med}:
        wells = [w for (w, gp) in med if gp == grp]
        full = [w for w in wells if n[(w, grp)] >= min_coverage * np.median([n[(x, grp)] for x in wells])]
        if len(full) >= min_wells:
            ref[grp], usable[grp] = float(np.median([med[(w, grp)] for w in full])), set(full)
    table = []
    for w, g in grids.items():
        shift = g.group.map(lambda grp: float(np.clip(ref[grp] - med[(w, grp)], -max_shift, max_shift))
                            if grp in usable and w in usable[grp] else 0.0)
        g["GR_N"] = g.GR_C + shift
        for grp in sorted({k[1] for k in med if k[0] == w}):
            table.append({"well": w, "group": grp, "samples_1m": n[(w, grp)], "median_gr": round(med[(w, grp)], 1),
                          "reference_median": round(ref[grp], 1) if grp in ref else None,
                          "shift_applied": round(float(shift[g.group == grp].iloc[0]), 1)})
    return table


def add_shale_flag(grid, zones):
    """Shale = GR-based volume of shale >= 0.5 with valid sonic, outside chalk zones. Calibrate cutoffs per area."""
    gr = grid.GR_N.rolling(5, center=True, min_periods=1).median()
    lo, hi = np.nanpercentile(gr, [5, 95])
    vsh = ((gr - lo) / (hi - lo)).clip(0, 1)
    grid["vsh"] = vsh
    grid["shale"] = (vsh >= 0.5) & grid.DT_C.notna() & ~pd.Series(zones).isin(EXCLUDE_ZONES).to_numpy()
    return grid
