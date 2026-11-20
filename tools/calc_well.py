"""Usage: python -X utf8 tools/calc_well.py <well>   (e.g. 30_7-1)
Reads extracted_data/<well>.json and writes converted_output/<well>.json. All numbers come from the tools modules."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import density, depth, gradient, pressure, units  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE / "extracted_data"


def r(v, n=4):
    return None if v is None else round(v, n)


def depth_block(m):
    return {"m": m, "ft": r(depth.m_to_ft(m), 2)}


def parse_range(s):
    """Return (from, to) numbers from 133-197 style text, or (v, v) for a single number."""
    if isinstance(s, (int, float)):
        return s, s
    nums = re.findall(r"\d+(?:\.\d+)?", str(s or ""))
    if not nums:
        return None, None
    return float(nums[0]), float(nums[-1])


def mw_block(gcc, depth_m=None):
    if gcc is None:
        return None
    psift = gradient.gcc_to_psift(gcc)
    out = {
        "g_cc": gcc,
        "ppg": r(gradient.psift_to_ppg(psift)),
        "kg_m3": r(density.gcc_to_kgm3(gcc), 2),
        "psi_ft": r(psift, 5),
        "kPa_m": r(gradient.psift_to_kpam(psift)),
        "MPa_m": r(gradient.psift_to_mpam(psift), 5),
        "bar_m": r(gradient.psift_to_barm(psift), 5),
    }
    if depth_m is not None:
        psi = pressure.hydrostatic_psi(psift, depth.m_to_ft(depth_m))
        out["pressure_at_depth"] = {
            "depth_m": depth_m,
            "psi": r(psi, 1),
            "bar": r(pressure.psi_to_bar(psi), 2),
            "MPa": r(pressure.psi_to_mpa(psi), 3),
        }
    return out


def ppg_block(ppg):
    return mw_block(density.ppg_to_gcc(ppg)) | {"ppg_as_input": ppg}


SKIP_TOP = {"data_quality", "images"}
SKIP_KEYS = {"source", "sources", "other_sources", "decision_ref", "decision_source_files"}
DEPTH_KEYS = ("depth_md_m", "depth_m", "depth_m_approx")
MW_KEYS = {"mw_sg": "mw", "frac_sg": "frac", "mw_gradient_g_cc": "mw"}
MW_FIELDS = (
    ("ppg", "ppg", 4), ("kg_m3", "kg_m3", 2), ("psi_ft", "psi_ft", 5),
    ("kPa_m", "kPa_m", 4), ("MPa_m", "MPa_m", 5), ("bar_m", "bar_m", 5),
)


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def ft_text(v):
    """Convert a number or 'a-b' text to ft, keeping the same shape."""
    if num(v):
        return r(depth.m_to_ft(v), 2)
    if isinstance(v, str) and re.fullmatch(r"\s*\d+(\.\d+)?\s*-\s*\d+(\.\d+)?\s*", v):
        a, b = parse_range(v)
        return f"{r(depth.m_to_ft(a), 2):g}-{r(depth.m_to_ft(b), 2):g}"
    return None


def augment(o, top=False):
    """Walk the original structure and add computed sibling keys; existing keys are untouched."""
    if isinstance(o, list):
        for x in o:
            augment(x)
        return
    if not isinstance(o, dict):
        return
    added = {}
    for k, v in list(o.items()):
        if k in SKIP_KEYS or (top and k in SKIP_TOP):
            continue
        if k.endswith("_m") or k in ("interval_m", "depth_md_m"):
            if k == "interval_m":
                a, b = parse_range(v)
                t = None if a is None else f"{r(depth.m_to_ft(a), 2):g}-{r(depth.m_to_ft(b), 2):g}"
            elif isinstance(v, list) and all(num(x) for x in v):
                t = [ft_text(x) for x in v]
            else:
                t = ft_text(v)
            if t is not None:
                added[k[:-2] + "_ft"] = t
        elif k in MW_KEYS and num(v):
            blk = mw_block(v)
            pre = k[:-3] if k.endswith("_sg") else k
            for suffix, field, n in MW_FIELDS:
                added[f"{pre}_{suffix}"] = blk[field]
            dk = next((x for x in DEPTH_KEYS if num(o.get(x))), None)
            if dk is None and k == "mw_sg":
                a, b = parse_range(o.get("depth_md_m"))
                dm = b
            else:
                dm = o.get(dk) if dk else None
            if dm is not None:
                pa = mw_block(v, dm)["pressure_at_depth"]
                added[f"{pre}_pressure_psi"] = pa["psi"]
                added[f"{pre}_pressure_bar"] = pa["bar"]
                added[f"{pre}_pressure_MPa"] = pa["MPa"]
        elif k == "mw_sg_range" and isinstance(v, list):
            added["mw_ppg_range"] = [r(mw_block(x)["ppg"]) for x in v]
            added["mw_psi_ft_range"] = [r(mw_block(x)["psi_ft"], 5) for x in v]
        else:
            augment(v)
    o.update(added)


def main(well):
    d = json.load(open(INPUT_DIR / f"{well}.json", encoding="utf-8"))
    for k, v in d.items():
        if k not in SKIP_TOP and k != "meta":
            augment(v)
    d["meta"]["calculations"] = {
        "script": "tools/calc_well.py",
        "tools_used": ["units.py", "depth.py", "density.py", "gradient.py", "pressure.py"],
        "note": "Original fields are unchanged; computed fields are added next to the value they derive from (_ft, _ppg, _kg_m3, _psi_ft, _kPa_m, _MPa_m, _bar_m, _pressure_psi/bar/MPa).",
        "assumptions": [
            "Mud weight sp.gr. is treated as g/cc.",
            "TVD is taken equal to MD (near-vertical well, source reports no TVD); pressure = psi/ft x depth ft. For ranged depths the deepest depth is used.",
            "Reverse conversions not in the table use the reciprocal of the tabled factor.",
            "Table bar -> MPa = 10 is inverted; 0.1 was used (1 bar = 0.1 MPa).",
        ],
        "unit_table_overrides": {"|".join(k): v for k, v in units.OVERRIDES.items()},
    }
    (BASE / "converted_output").mkdir(exist_ok=True)
    path = BASE / "converted_output" / f"{well}.json"
    json.dump(d, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
