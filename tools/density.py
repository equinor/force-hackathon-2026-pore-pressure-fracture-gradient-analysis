from units import convert


def ppg_to_kgm3(v):
    return convert(v, "ppg", "kg/m3")


def gcc_to_kgm3(v):
    return convert(v, "g/cc", "kg/m3")


def gcc_to_ppg(v):
    """g/cc -> psi/ft -> ppg, both steps from the table."""
    return convert(convert(v, "g/cc", "psi/ft"), "psi/ft", "ppg")


def ppg_to_gcc(v):
    return convert(convert(v, "ppg", "psi/ft"), "psi/ft", "g/cc")
