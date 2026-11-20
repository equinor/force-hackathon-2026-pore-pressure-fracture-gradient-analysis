from units import convert


def psift_to_kpam(v):
    return convert(v, "psi/ft", "kPa/m")


def psift_to_mpam(v):
    return convert(v, "psi/ft", "MPa/m")


def psift_to_barm(v):
    return convert(v, "psi/ft", "bar/m")


def kpam_to_psift(v):
    return convert(v, "kPa/m", "psi/ft")


def psift_to_ppg(v):
    return convert(v, "psi/ft", "ppg")


def psift_to_gcc(v):
    return convert(v, "psi/ft", "g/cc")


def gcc_to_psift(v):
    return convert(v, "g/cc", "psi/ft")


def ppg_to_psift(v):
    return convert(v, "ppg", "psi/ft")
