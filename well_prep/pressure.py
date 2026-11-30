"""Calibration data for pore-pressure work: RFT formation pressures, LOT/FIT, kicks, losses, mud weights.

Sources: HQPD CSV (NPD high quality pressure data) where available, Sodir Factpages LOT/mud tables otherwise.
Pressures are bar absolute; gradients are g/cm3 (= sg). Depths are recomputed to TVD MSL with our survey.
"""
import csv
import io

import numpy as np
import pandas as pd

from . import config

BAR_PER_M_PER_SG = 0.0980665


def _sections(path):
    cur, out = None, {}
    for line in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith('"#') or s.startswith("#"):
            cur = s.strip('"').lstrip("#")
            out[cur] = []
        elif cur is not None and s:
            out[cur].append(line)
    return out


def _rows(sec, prefix):
    for k, v in sec.items():
        if k.startswith(prefix):
            return list(csv.DictReader(io.StringIO("\n".join(v))))
    return []


def _f(x):
    try:
        v = float(x)
        return v if v > -900 else np.nan
    except (TypeError, ValueError):
        return np.nan


def _hqpd_files(well):
    base = config.safe(well)
    return sorted(config.DATA.glob(f"*/{base}/TEST_FLUID_AND_PRESSURE/{base}_FM_PRESS_COMPUTED_HQPD_1.CSV"))


def load_calibration(well, survey, kb_m):
    """DataFrame: well, kind, md_rkb, tvd_msl, tvd_rkb, value, unit, comment, source (kind: RFT, LOT, FIT, KICK,
    LOSS, MUD_WEIGHT, OP_PORE_PRESSURE, OP_FRAC_GRADIENT, OP_OVERBURDEN)."""
    rec = []

    def add(kind, md, value, unit, comment="", source="HQPD"):
        if np.isnan(md) or value is None or np.isnan(value):
            return
        tvd_rkb = float(survey.tvd_rkb(md))
        rec.append({"well": well, "kind": kind, "md_rkb": md, "tvd_rkb": tvd_rkb, "tvd_msl": tvd_rkb - kb_m,
                    "value": value, "unit": unit, "comment": comment, "source": source})

    for path in _hqpd_files(well) + _hqpd_files(f"{well} R"):
        sec = _sections(path)
        for r in _rows(sec, "Pressure Surveys Details"):
            p = _f(r.get("Formation Pres. - SG"))
            if np.isnan(p):
                p = _f(r.get("Formation Pres. - HPG"))
            add("RFT", _f(r.get("Depth MD RKB")), p, "bar", r.get("Comment", ""))
        for r in _rows(sec, "Formation Integrity"):
            kind = "LOT" if "LOT" in (r.get("Test Type Name") or "") else "FIT"
            add(kind, _f(r.get("Casing Depth MD RKB")), _f(r.get("Gradient")), "sg")
        for r in _rows(sec, "Kick"):
            add("KICK", _f(r.get("Depth MD RKB")), 1.0, "flag", r.get("Comment", ""))
        for r in _rows(sec, "Lost Circulation"):
            add("LOSS", _f(r.get("Depth MD RKB")), _f(r.get("Mud Weight")) if r.get("Mud Weight") else 1.0, "sg",
                r.get("Comments", ""))
        for r in _rows(sec, "Mud Weight Details"):
            add("MUD_WEIGHT", _f(r.get("Depth MD RKB")), _f(r.get("Mud Density")), "sg", r.get("Mud Type Name", ""))
        for r in _rows(sec, "Pore Pressure, Fracture"):
            md = _f(r.get("Depth MD RKB"))
            add("OP_PORE_PRESSURE", md, _f(r.get("Pore Pressure Gradient")), "sg", source="HQPD operator")
            add("OP_FRAC_GRADIENT", md, _f(r.get("Fracture Gradient")), "sg", source="HQPD operator")
            add("OP_OVERBURDEN", md, _f(r.get("Overburden Gradient")), "sg", source="HQPD operator")

    df = pd.DataFrame(rec)
    if not df.empty:
        rft = df.kind == "RFT"
        df.loc[rft, "gradient_sg_tvdrkb"] = df.loc[rft, "value"] / (BAR_PER_M_PER_SG * df.loc[rft, "tvd_rkb"])
        df = df.drop_duplicates(["kind", "md_rkb", "value"]).reset_index(drop=True)
    return df


def sodir_calibration(info, well, survey, kb_m):
    """LOT/FIT and mud weights from the Factpages tables (used for wells without HQPD, e.g. 30/7-3)."""
    rec = []
    for c in info["casing"]:
        if c["lot_sg"] and c["casing_md"]:
            tvd = float(survey.tvd_rkb(c["casing_md"]))
            rec.append({"well": well, "kind": "LOT", "md_rkb": c["casing_md"], "tvd_rkb": tvd, "tvd_msl": tvd - kb_m,
                        "value": c["lot_sg"], "unit": "sg", "comment": "casing shoe", "source": "Sodir"})
    for m in info["mud"]:
        if m["mw_sg"] and m["md"]:
            tvd = float(survey.tvd_rkb(m["md"]))
            rec.append({"well": well, "kind": "MUD_WEIGHT", "md_rkb": m["md"], "tvd_rkb": tvd, "tvd_msl": tvd - kb_m,
                        "value": m["mw_sg"], "unit": "sg", "comment": m["type"], "source": "Sodir"})
    return pd.DataFrame(rec)
