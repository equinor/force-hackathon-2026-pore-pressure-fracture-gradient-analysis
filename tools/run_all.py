"""Single entry point: python -X utf8 tools/run_all.py [well ...]
Runs calc_well.py (which uses units, depth, density, gradient, pressure) on every extracted_data/*.json
(or only the named wells) and writes converted_output/<well>.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import calc_well

DATA = calc_well.INPUT_DIR


def main(wells):
    wells = wells or sorted(p.stem for p in DATA.glob("*.json"))
    failed = []
    for w in wells:
        try:
            calc_well.main(w)
        except Exception as e:
            failed.append(w)
            print(f"FAILED {w}: {type(e).__name__}: {e}")
    print(f"done: {len(wells) - len(failed)}/{len(wells)} wells")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
