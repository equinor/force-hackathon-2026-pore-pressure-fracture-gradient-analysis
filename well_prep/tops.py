"""Well metadata (re-entries merged), tops table in MD/TVD MSL/TVD BML and cross-well harmonisation."""
import numpy as np
import pandas as pd

from . import config, sodir

EXCLUDE_UNITS = {"NO FORMAL NAME"}


def well_info(well):
    """Factpages content for `well`; a re-entry ('<well> R') overrides TD, adds deeper tops and hole sections."""
    info = sodir.fetch_well(well)
    r = f"{well} R"
    if r not in config.NPDID:
        return {**info, "anchor": None, "reentry": None}
    re = sodir.fetch_well(r)
    r_units = {t["unit"] for t in re["tops"]}
    tops = re["tops"] + [t for t in info["tops"] if t["unit"] not in r_units]
    meta = {**info["meta"], **{k: v for k, v in re["meta"].items() if v is not None and k != "kb_m"}}
    anchor = (re["meta"]["td_md_rkb"], re["meta"]["td_tvd_rkb"]) if re["meta"]["td_tvd_rkb"] else None
    casing = info["casing"] + [c for c in re["casing"] if c not in info["casing"]]
    return {"well": well, "meta": meta, "tops": sorted(tops, key=lambda t: t["md_rkb"]), "casing": casing,
            "mud": info["mud"] + re["mud"], "anchor": anchor, "reentry": r}


def level(unit):
    return "GROUP" if unit.endswith(" GP") else "FORMATION"


def tops_table(infos, surveys):
    rows = []
    for well, info in infos.items():
        sv, wd = surveys[well], info["meta"]["water_depth_m"] or np.nan
        seen = set()
        for t in info["tops"]:
            tvd_msl = float(sv.tvd_msl(t["md_rkb"]))
            rows.append({"well": well, "unit": t["unit"], "level": level(t["unit"]), "md_rkb": t["md_rkb"],
                         "tvd_rkb": float(sv.tvd_rkb(t["md_rkb"])), "tvd_msl": tvd_msl,
                         "tvd_bml": tvd_msl - wd, "first_occurrence": t["unit"] not in seen})
            seen.add(t["unit"])
    return pd.DataFrame(rows)


def harmonise(tops, min_wells=2):
    """Master column: units (first occurrence) found in >= min_wells wells, ordered by median TVD MSL."""
    first = tops[tops.first_occurrence & ~tops.unit.isin(EXCLUDE_UNITS)]
    n = first.groupby("unit").well.nunique()
    keep = n[n >= min_wells].index
    h = first[first.unit.isin(keep)].copy()
    order = h.groupby("unit").tvd_msl.median().sort_values().index.tolist()
    h["rank"] = h.unit.map({u: i for i, u in enumerate(order)})
    return h.sort_values(["well", "rank"]).reset_index(drop=True), order


def assign_zones(tvd_msl, well_tops):
    """Zone (deepest harmonised top at/above each sample), parent group and 0-1 position inside the zone.

    A zone runs down to the next harmonised top of the same well; depths above the first top are 'ABOVE'."""
    wt = well_tops.sort_values(["tvd_msl", "level"], ascending=[True, False])  # FORMATION after GROUP at equal depth
    tops_d = wt.tvd_msl.to_numpy()
    idx = np.searchsorted(tops_d, tvd_msl, side="right") - 1
    names = np.array(["ABOVE"] + wt.unit.tolist(), dtype=object)
    zone = names[idx + 1]
    groups = wt[wt.level == "GROUP"]
    gi = np.searchsorted(groups.tvd_msl.to_numpy(), tvd_msl, side="right") - 1
    group = np.array(["ABOVE"] + groups.unit.tolist(), dtype=object)[gi + 1]
    upper = np.concatenate([[np.nan], tops_d])[idx + 1]
    lower = np.concatenate([tops_d, [np.nan]])[idx + 1]
    frac = (tvd_msl - upper) / (lower - upper)
    return zone, group, frac
