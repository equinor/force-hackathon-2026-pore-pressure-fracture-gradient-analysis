"""Deviation surveys -> MD to TVD with the minimum curvature method."""
import re

import numpy as np

from . import config


def _base(well):
    return well.replace(" R", "")  # re-entry R uses the parent wellbore's survey/log folder


def _floats(line, n):
    parts = line.split()
    if len(parts) != n:
        return None
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None


def _read_tigress(path):
    rows = []
    for line in path.read_text(errors="ignore").split("CDMETH")[0].splitlines():
        v = _floats(line, 3)
        if v:
            rows.append(v)
    return rows


def _read_plain3(path):
    rows = []
    for line in path.read_text(errors="ignore").splitlines():
        v = _floats(line, 3)
        if v:
            rows.append(v)
    return rows


def _read_tab_dev(path):
    """Tab-separated table with DEPTH, DEVI and HAZI columns (30/7-5)."""
    lines = path.read_text(errors="ignore").splitlines()
    head = lines[0].split()
    i_md, i_inc, i_az = head.index("DEPTH"), head.index("DEVI"), head.index("HAZI")
    rows = []
    for line in lines[1:]:
        p = line.split()
        if len(p) == len(head):
            rows.append([float(p[i_md]), float(p[i_inc]), float(p[i_az])])
    return rows


def read_stations(well):
    """Return (array [[MD, inc deg, azi deg], ...], source label); None if no usable survey is available."""
    base = _base(well)
    for pattern, reader in (("*DEV.ASC", _read_tigress), ("*ORIGINAL_SURVEY_POINTS*.ASC", _read_plain3)):
        for f in config.find_files(base, "WELL_PATH", pattern):
            rows = reader(f)
            if len(rows) >= 2:
                return np.array(sorted(set(map(tuple, rows)))), f.name
    for f in config.find_files(base, "WELL_PATH", "*DEV.TXT"):
        try:
            rows = _read_tab_dev(f)
        except (ValueError, IndexError):
            continue
        if len(rows) >= 2:
            return np.array(sorted(set(map(tuple, rows)))), f.name
    return None, "assumed vertical (no parseable survey)"


class Survey:
    """Minimum-curvature trajectory. Above the first station the hole is vertical; below the last station the
    last inclination/azimuth are held (see `last_station_md`)."""

    def __init__(self, stations, source, kb_m, anchor=None):
        """`anchor` = (MD, TVD RKB) of a deeper known point (e.g. re-entry TD) used below the last survey station."""
        self.source, self.kb = source, kb_m
        if stations is None:
            stations = np.array([[0.0, 0.0, 0.0], [10000.0, 0.0, 0.0]])
        md, inc, azi = stations[:, 0], np.radians(stations[:, 1]), np.radians(np.unwrap(np.radians(stations[:, 2])))
        self.stations = stations
        self.last_station_md = float(md[-1])
        self.assumed_vertical = source.startswith("assumed")
        self.md0 = float(md[0])
        grid = np.arange(md[0], md[-1] + 0.25, 0.5)
        di = np.interp(grid, md, inc)
        da = np.interp(grid, md, azi)
        tvd, north, east = [self.md0], [0.0], [0.0]
        for i in range(1, len(grid)):
            i1, i2, a1, a2 = di[i - 1], di[i], da[i - 1], da[i]
            cos_dl = np.cos(i2 - i1) - np.sin(i1) * np.sin(i2) * (1 - np.cos(a2 - a1))
            dl = np.arccos(np.clip(cos_dl, -1, 1))
            rf = 1.0 if dl < 1e-9 else 2 / dl * np.tan(dl / 2)
            h = (grid[i] - grid[i - 1]) / 2 * rf
            tvd.append(tvd[-1] + h * (np.cos(i1) + np.cos(i2)))
            north.append(north[-1] + h * (np.sin(i1) * np.cos(a1) + np.sin(i2) * np.cos(a2)))
            east.append(east[-1] + h * (np.sin(i1) * np.sin(a1) + np.sin(i2) * np.sin(a2)))
        self._md, self._tvd, self._n, self._e = grid, np.array(tvd), np.array(north), np.array(east)
        self._last_inc = float(inc[-1])
        self.anchor = anchor if anchor and anchor[0] > self._md[-1] and anchor[1] is not None else None

    def tvd_rkb(self, md):
        md = np.asarray(md, dtype=float)
        out = np.interp(md, self._md, self._tvd)
        out = np.where(md < self._md[0], md, out)
        below = md > self._md[-1]
        held = self._tvd[-1] + (md - self._md[-1]) * np.cos(self._last_inc)
        if self.anchor:
            a_md, a_tvd = self.anchor
            lin = self._tvd[-1] + (md - self._md[-1]) * (a_tvd - self._tvd[-1]) / (a_md - self._md[-1])
            held = np.where(md <= a_md, lin, a_tvd + (md - a_md) * np.cos(self._last_inc))
        return np.where(below, held, out)

    def tvd_msl(self, md):
        return self.tvd_rkb(md) - self.kb

    def inclination_deg(self, md):
        return np.degrees(np.interp(np.asarray(md, dtype=float), self.stations[:, 0], np.radians(self.stations[:, 1])))

    def offsets(self, md):
        md = np.asarray(md, dtype=float)
        return np.interp(md, self._md, self._n), np.interp(md, self._md, self._e)


def tigress_tvd_column(path):
    """MD/TVD pairs of the precomputed table in a Tigress DEV.ASC file (used to cross-check our computation)."""
    text = path.read_text(errors="ignore")
    if "CDMETH" not in text:
        return None
    pairs = []
    for line in text.split("CDMETH")[1].splitlines():
        v = _floats(line, 4)
        if v:
            pairs.append((v[0], v[3]))
    return np.array(pairs) if pairs else None


def load_survey(well, kb_m, anchor=None):
    st, src = read_stations(well)
    return Survey(st, src, kb_m, anchor)
