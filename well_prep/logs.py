"""Full-resolution curves from the LIS (.LTI) files, mapped to a standard curve set."""
import numpy as np
from dlisio import lis

from . import config

# standard curve -> candidate mnemonics, best first (H* are the edited/merged hybrid curves)
CURVES = {
    "GR": ["HGR", "GR"],
    "DT": ["HDT", "DT"],
    "RES_DEEP": ["HRD", "ILD", "LLD"],
    "RES_MED": ["HRM", "LLS", "ILM"],
    "RES_SHAL": ["HRS", "SFL", "SFLU", "MSFL"],
    "RHOB": ["HRHO", "RHOB"],
    "DRHO": ["HDRH", "DRHO"],
    "NPHI": ["HPHI", "NPHI"],
    "CALI": ["HCAL", "CALI"],
    "SP": ["SP"],
}


def read_curve_sets(path):
    """List of {mnemonic: array} for every curve set (data format spec) in the LIS file; nulls become NaN."""
    sets = []
    for lf in lis.load(str(path)):
        for fmt in lf.data_format_specs():
            arr = lis.curves(lf, fmt)
            d = {n.strip(): np.asarray(arr[n], dtype=float) for n in arr.dtype.names}
            for k, v in d.items():
                if k != "DEPT":
                    d[k] = np.where(np.isclose(v, config.NULL) | (v <= -900), np.nan, v)
            sets.append(d)
    return sets


def _onto(grid, depth, values, max_gap=0.5):
    ok = ~np.isnan(values)
    if ok.sum() < 2:
        return np.full(grid.shape, np.nan)
    d, v = depth[ok], values[ok]
    out = np.interp(grid, d, v, left=np.nan, right=np.nan)
    j = np.clip(np.searchsorted(d, grid), 1, len(d) - 1)
    near = np.minimum(np.abs(grid - d[j - 1]), np.abs(grid - d[j]))
    out[near > max_gap] = np.nan
    return out


def load_well_logs(well):
    """Return (dict of std curve -> array on the master MD grid incl. 'MD', source report) or (None, [])."""
    files = config.find_files(well.replace(" R", ""), "WELL_LOG", "*.LTI")
    if not files:
        return None, []
    sets = read_curve_sets(files[0])
    master = max(sets, key=lambda s: np.nanmax(s["DEPT"]) - np.nanmin(s["DEPT"]))["DEPT"]
    out, report = {"MD": master}, []
    for std, cands in CURVES.items():
        acc, used = np.full(master.shape, np.nan), []
        for mn in cands:
            for s in sets:
                if mn in s:
                    new = _onto(master, s["DEPT"], s[mn])
                    fill = np.isnan(acc) & ~np.isnan(new)
                    if fill.any():
                        acc[fill] = new[fill]
                        used.append(mn)
        out[std] = acc
        ok = ~np.isnan(acc)
        report.append({"curve": std, "from": sorted(set(used), key=used.index),
                       "md_min": float(master[ok].min()) if ok.any() else None,
                       "md_max": float(master[ok].max()) if ok.any() else None,
                       "pct_valid": round(100 * float(ok.mean()), 1)})
    steps = {"median_step_m": round(float(np.median(np.diff(master))), 4), "samples": int(len(master)),
             "file": files[0].name}
    return out, report + [steps]
