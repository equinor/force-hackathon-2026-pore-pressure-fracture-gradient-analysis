"""Resample offset-well logs so that one stratigraphic unit has the same top, base and thickness as in a target well.

Works on the QC'd 1 m TVD MSL grids in data/derived/logs (built from the composite-log WELL_LOG LIS files) and the
harmonised tops. For each offset well the depth axis is warped piecewise-linearly:
  above the unit  -> rigid shift so the unit top lands on the target top
  inside the unit -> linear stretch/squeeze so the base lands on the target base
  below the unit  -> rigid shift so the unit base lands on the target base
Thicker units are down-sampled (block average over the source interval of each new sample, flags use "any"),
thinner units are up-sampled (linear interpolation, no bridging of NaN gaps).

Usage: python -m well_prep.resample_zone --target 30/7-2 --unit "Hordaland Gp."
"""
import argparse
import json

import numpy as np
import pandas as pd

from . import config

FLAG_PREFIX = "f_"
CATEGORICAL = ["zone", "group"]
CONTINUOUS_SKIP = {"well", "tvd_msl", "tvd_bml", "shale", *CATEGORICAL}


def norm_unit(name):
    return " ".join(name.upper().replace(".", " ").split())


def unit_interval(harm, well, unit):
    """(top, base) in TVD MSL of a unit; the base is the next top of the same or higher rank (top of the next group for a group)."""
    h = harm[harm.well == well].sort_values(["tvd_msl", "rank"])
    key = h.unit.map(norm_unit)
    rows = h[key == norm_unit(unit)]
    if rows.empty:
        return None
    r = rows.iloc[0]
    deeper = h[(h.tvd_msl > r.tvd_msl) & (h.level == r.level)]
    if deeper.empty:
        return None
    return float(r.tvd_msl), float(deeper.tvd_msl.iloc[0])


class DepthWarp:
    """Piecewise-linear map from source depth to the target frame, anchored on the unit top and base."""

    def __init__(self, src_top, src_base, tgt_top, tgt_base):
        self.src_top, self.src_base, self.tgt_top, self.tgt_base = src_top, src_base, tgt_top, tgt_base
        self.scale = (tgt_base - tgt_top) / (src_base - src_top)
        self.shift_above = tgt_top - src_top
        self.shift_below = tgt_base - src_base

    def forward(self, z):
        z = np.asarray(z, float)
        return np.where(z < self.src_top, z + self.shift_above,
                        np.where(z > self.src_base, z + self.shift_below,
                                 self.tgt_top + (z - self.src_top) * self.scale))

    def inverse(self, zt):
        zt = np.asarray(zt, float)
        return np.where(zt < self.tgt_top, zt - self.shift_above,
                        np.where(zt > self.tgt_base, zt - self.shift_below,
                                 self.src_top + (zt - self.tgt_top) / self.scale))


def _interp(z_src, v, z_at):
    """Linear interpolation that returns NaN if either neighbouring source sample is NaN or outside the data."""
    i = np.searchsorted(z_src, z_at)
    ok = (i > 0) & (i < len(z_src))
    i = np.clip(i, 1, len(z_src) - 1)
    z0, z1 = z_src[i - 1], z_src[i]
    w = (z_at - z0) / (z1 - z0)
    out = v[i - 1] * (1 - w) + v[i] * w
    return np.where(ok, out, np.nan)


def _block(z_src, v, lo, hi, how="mean"):
    """Statistic of source samples with lo <= z < hi (NaNs ignored); NaN where the block has no valid sample."""
    a, b = np.searchsorted(z_src, lo), np.searchsorted(z_src, hi)
    valid = ~np.isnan(v)
    cs = np.concatenate([[0.0], np.cumsum(np.where(valid, v, 0.0))])
    cn = np.concatenate([[0], np.cumsum(valid)])
    n, s = cn[b] - cn[a], cs[b] - cs[a]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
    if how == "any":
        return np.where(n > 0, (s > 0).astype(float), np.nan)
    return np.where(n > 0, mean, np.nan)


def warp_log(df, warp, step=config.GRID_STEP_M):
    """Resample one well grid onto a new regular grid in the target depth frame."""
    z_src = df.tvd_msl.to_numpy(float)
    lo, hi = np.ceil(warp.forward(z_src[0]) - 0.5), np.floor(warp.forward(z_src[-1]) - 0.5)
    z_new = np.arange(lo, hi + 1) + 0.5
    z_inv = warp.inverse(z_new)
    half = step / 2
    z_inv_lo, z_inv_hi = warp.inverse(z_new - half), warp.inverse(z_new + half)
    squeeze = (z_new > warp.tgt_top) & (z_new < warp.tgt_base) & (warp.scale < 1)
    nearest = np.clip(np.searchsorted(z_src, z_inv), 1, len(z_src) - 1)
    nearest = np.where(np.abs(z_src[nearest - 1] - z_inv) <= np.abs(z_src[nearest] - z_inv), nearest - 1, nearest)

    out = {"well": df.well.iloc[0], "tvd_msl": z_new, "tvd_msl_orig": z_inv}
    for col in df.columns:
        if col in CONTINUOUS_SKIP:
            continue
        v = df[col].to_numpy(float)
        if col.startswith(FLAG_PREFIX):
            out[col] = np.where(squeeze, _block(z_src, v, z_inv_lo, z_inv_hi, "any"), v[nearest])
        else:
            out[col] = np.where(squeeze, _block(z_src, v, z_inv_lo, z_inv_hi), _interp(z_src, v, z_inv))
    vs = df.shale.to_numpy(float)
    out["shale"] = np.where(squeeze, _block(z_src, vs, z_inv_lo, z_inv_hi), _interp(z_src, vs, z_inv)) >= 0.5
    for col in CATEGORICAL:
        out[col] = df[col].to_numpy()[nearest]
    res = pd.DataFrame(out)
    res["tvd_bml"] = res.tvd_msl - (df.tvd_msl - df.tvd_bml).iloc[0] - warp.shift_above
    if "n_native" in res:
        res["n_native"] = res["n_native"].round()
    return res[["well", "tvd_msl", "tvd_bml", "tvd_msl_orig", *[c for c in df.columns if c in res.columns
                                                                 and c not in ("well", "tvd_msl", "tvd_bml")]]]


def run(target, unit, derived=config.DERIVED):
    harm = pd.read_csv(derived / "tops_harmonised.csv")
    tgt = unit_interval(harm, target, unit)
    if tgt is None:
        raise SystemExit(f"{unit!r} has no top/base in {target}")
    rows, grids_in, grids_out = [], {}, {}
    for f in sorted((derived / "logs").glob("*.csv")):
        well = f.stem.replace("_", "/", 1).replace("_", " ")
        df = pd.read_csv(f)
        grids_in[well] = df
        src = unit_interval(harm, well, unit)
        row = {"well": well, "target_top": tgt[0], "target_base": tgt[1], "target_thickness": tgt[1] - tgt[0]}
        if well == target:
            row.update(status="target (unchanged)", src_top=tgt[0], src_base=tgt[1], src_thickness=tgt[1] - tgt[0],
                       shift_above_m=0.0, scale=1.0, shift_below_m=0.0, operation="none")
            grids_out[well] = df.assign(tvd_msl_orig=df.tvd_msl)
        elif src is None or df.tvd_msl.max() < src[1] or df.tvd_msl.min() > src[0]:
            row.update(status="skipped: unit not fully covered by the log")
        else:
            w = DepthWarp(*src, *tgt)
            grids_out[well] = warp_log(df, w)
            row.update(status="resampled", src_top=src[0], src_base=src[1], src_thickness=src[1] - src[0],
                       shift_above_m=w.shift_above, scale=w.scale, shift_below_m=w.shift_below,
                       operation="down-sample (squeeze)" if w.scale < 1 else "up-sample (stretch)")
        rows.append(row)
    return pd.DataFrame(rows), grids_in, grids_out, tgt


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", default="30/7-2")
    ap.add_argument("--unit", default="Hordaland Gp.")
    args = ap.parse_args()
    from . import resample_plots

    shifts, grids_in, grids_out, tgt = run(args.target, args.unit)
    slug = f"{config.safe(args.target)}_{norm_unit(args.unit).replace(' ', '_')}"
    out_dir = config.DERIVED / "resampled" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    for well, g in grids_out.items():
        g.to_csv(out_dir / f"{config.safe(well)}.csv", index=False, float_format="%.6g")
    shifts.round(3).to_csv(out_dir / "shifts.csv", index=False)
    (out_dir / "shifts.json").write_text(json.dumps(
        {"target": args.target, "unit": norm_unit(args.unit), "top": tgt[0], "base": tgt[1],
         "wells": shifts.round(3).where(shifts.notna(), None).to_dict("records")}, indent=2))
    resample_plots.before_after(grids_in, grids_out, shifts, args.target, args.unit, out_dir / f"{slug}_before_after.png")
    resample_plots.zone_detail(grids_out, shifts, args.target, args.unit, out_dir / f"{slug}_zone_detail.png")
    pd.set_option("display.width", 250)
    print(shifts.drop(columns=["target_top", "target_base", "target_thickness"]).round(2).to_string(index=False))
    print(f"\ntarget {args.target}: {args.unit} top {tgt[0]:.2f} m, base {tgt[1]:.2f} m, thickness {tgt[1] - tgt[0]:.2f} m TVD MSL")
    print(f"outputs in {out_dir}")


if __name__ == "__main__":
    main()
