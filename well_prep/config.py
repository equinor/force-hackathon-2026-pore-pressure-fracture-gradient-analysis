"""Paths, well registry and conventions shared by the well_prep modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "composite_logs"
DERIVED = ROOT / "data" / "derived"
SODIR_CACHE = DERIVED / "sodir"

# Sodir NPDID per wellbore (Factpages page id)
NPDID = {"30/7-1": 384, "30/7-2": 385, "30/7-3": 386, "30/7-4": 387, "30/7-5": 388, "30/7-6": 389,
         "30/7-7": 390, "30/7-8": 216, "30/7-6 R": 507, "30/7-8 R": 506}
WELLS = list(NPDID)
# wells with their own data folder in the export (a re-entry 'R' is merged into its parent wellbore)
MAIN_WELLS = [w for w in NPDID if not w.endswith(" R")]
LOG_WELLS = ["30/7-2", "30/7-3", "30/7-4", "30/7-6", "30/7-7", "30/7-8"]

NULL = -999.25
GRID_STEP_M = 1.0  # common TVD grid


def safe(well):
    return well.replace("/", "_").replace(" ", "_")


def find_files(well, kind, pattern):
    """Files under data/composite_logs/*/<well>/<kind>/ matching a glob pattern (the export has several roots)."""
    return sorted(DATA.glob(f"*/{safe(well)}/{kind}/{pattern}"))
