from units import convert


def psi_to_bar(v):
    return convert(v, "psi", "bar")


def bar_to_psi(v):
    return convert(v, "bar", "psi")


def bar_to_mpa(v):
    return convert(v, "bar", "MPa")


def psi_to_mpa(v):
    return bar_to_mpa(psi_to_bar(v))


def hydrostatic_psi(gradient_psi_ft, depth_ft):
    """Pressure = gradient x depth."""
    if gradient_psi_ft is None or depth_ft is None:
        return None
    return gradient_psi_ft * depth_ft
