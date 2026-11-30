"""Sodir (NPD) Factpages wellbore pages -> metadata, tops, casing/LOT and mud tables (cached as JSON)."""
import json
import re
import urllib.request
from html.parser import HTMLParser

from . import config

URL = "https://factpages.sodir.no/en/wellbore/PageView/Exploration/All/{}"


class _TableParser(HTMLParser):
    """Collect every <table> as {caption: [[cell text fragments], ...]}."""

    def __init__(self):
        super().__init__()
        self.tables, self._caption, self._rows, self._cell = {}, None, None, None
        self._in_caption = False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._caption, self._rows = None, []
        elif tag == "caption":
            self._in_caption, self._caption = True, ""
        elif tag == "tr" and self._rows is not None:
            self._rows.append([])
        elif tag in ("td", "th") and self._rows:
            self._cell = []

    def handle_endtag(self, tag):
        if tag == "caption":
            self._in_caption = False
        elif tag in ("td", "th") and self._cell is not None and self._rows:
            self._rows[-1].append(self._cell)
            self._cell = None
        elif tag == "table" and self._rows is not None:
            if self._caption:
                self.tables[self._caption.strip()] = self._rows
            self._rows = None

    def handle_data(self, data):
        text = data.strip()
        if not text:
            return
        if self._in_caption:
            self._caption += text
        elif self._cell is not None:
            self._cell.append(text)


def _num(text):
    try:
        return float(str(text).replace(",", "."))
    except ValueError:
        return None


def parse_page(html):
    p = _TableParser()
    p.feed(html)
    t = p.tables

    general = {}
    for row in t.get("General information", []):
        if len(row) == 2 and row[0] and row[1]:
            general[row[0][0]] = " ".join(row[1])

    def pick(prefix):
        return next((_num(v) for k, v in general.items() if k.startswith(prefix)), None)

    meta = {
        "kb_m": pick("Kelly bushing elevation"),
        "water_depth_m": pick("Water depth"),
        "td_md_rkb": pick("Total depth (MD)"),
        "td_tvd_rkb": pick("Final vertical depth"),
        "max_inclination_deg": pick("Maximum inclination"),
    }

    tops = [{"md_rkb": _num(r[0][0]), "unit": r[1][0]}
            for r in t.get("Lithostratigraphy", [])[1:]
            if len(r) == 2 and r[0] and r[1] and _num(r[0][0]) is not None]

    casing_rows = next((v for k, v in t.items() if k.lower().startswith("casing and leak")), [])
    casing = []
    for row in casing_rows[1:]:
        c = [" ".join(x) for x in row]
        if len(c) >= 7:
            casing.append({"type": c[0], "casing_in": c[1], "casing_md": _num(c[2]), "hole_in": c[3],
                           "hole_md": _num(c[4]), "lot_sg": _num(c[5]), "test": c[6]})

    mud = []
    for row in t.get("Drilling mud", [])[1:]:
        c = [" ".join(x) for x in row]
        if len(c) >= 6 and _num(c[0]) is not None:
            mud.append({"md": _num(c[0]), "mw_sg": _num(c[1]), "type": c[4]})

    return {"meta": meta, "tops": tops, "casing": casing, "mud": mud}


def fetch_well(well, refresh=False):
    """Parsed Factpages content for a wellbore name such as '30/7-3'; cached under data/derived/sodir."""
    config.SODIR_CACHE.mkdir(parents=True, exist_ok=True)
    cache = config.SODIR_CACHE / f"{config.safe(well)}.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    req = urllib.request.Request(URL.format(config.NPDID[well]), headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", errors="ignore")
    out = parse_page(html)
    out["well"], out["npdid"] = well, config.NPDID[well]
    cache.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def _inches(text):
    m = re.match(r"(\d+)(?:\s+(\d+)/(\d+))?", str(text).strip())
    if not m:
        return None
    return float(m.group(1)) + (int(m.group(2)) / int(m.group(3)) if m.group(2) else 0.0)


def hole_sizes(casing_rows):
    """[(hole depth MD, hole diameter in)] sorted by depth; fractional inches such as '17 1/2' are parsed."""
    steps = [(r["hole_md"], _inches(r["hole_in"])) for r in casing_rows if r["hole_md"] and _inches(r["hole_in"])]
    return sorted(steps)
