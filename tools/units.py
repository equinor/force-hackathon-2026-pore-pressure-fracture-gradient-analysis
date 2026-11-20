"""Conversion factors from the unit table. Every conversion multiplies by a single factor."""

# (category, from, to) -> multiply by. Values exactly as in the table.
TABLE = {
    ("depth", "ft", "m"): 0.3048,
    ("depth", "m", "ft"): 3.2808,
    ("pressure", "psi", "bar"): 0.06894757,
    ("pressure", "bar", "psi"): 14.503774,
    ("pressure", "bar", "MPa"): 10,  # table value; physically wrong, see OVERRIDES
    ("pressure_gradient", "psi/ft", "kPa/m"): 22.62,
    ("pressure_gradient", "psi/ft", "MPa/m"): 0.02262,
    ("pressure_gradient", "psi/ft", "bar/m"): 0.226206,
    ("pressure_gradient", "kPa/m", "psi/ft"): 0.04421,
    ("pressure_gradient", "psi/ft", "ppg"): 19.25,
    ("pressure_gradient", "psi/ft", "g/cc"): 2.30666,
    ("density", "ppg", "kg/m3"): 119.8264,
    ("density", "g/cc", "kg/m3"): 1000,
}

# 1 bar = 0.1 MPa (1 MPa = 10 bar). The table lists 10, which is inverted.
OVERRIDES = {
    ("pressure", "bar", "MPa"): {
        "table_value": 10,
        "used": 0.1,
        "reason": "1 MPa = 10 bar, so bar -> MPa must multiply by 0.1",
    }
}

FACTORS = {k: OVERRIDES.get(k, {}).get("used", v) for k, v in TABLE.items()}
CATEGORY_OF = {(a, b): c for (c, a, b) in FACTORS}


def factor(frm, to):
    """Return the direct table factor, else the reciprocal of the reverse entry."""
    if frm == to:
        return 1.0, "identity"
    if (frm, to) in CATEGORY_OF:
        return FACTORS[(CATEGORY_OF[(frm, to)], frm, to)], "table"
    if (to, frm) in CATEGORY_OF:
        return 1.0 / FACTORS[(CATEGORY_OF[(to, frm)], to, frm)], "reciprocal of table"
    raise KeyError(f"No conversion {frm} -> {to}")


def convert(value, frm, to):
    if value is None:
        return None
    return value * factor(frm, to)[0]
