"""Turn well logs into pore-pressure/fracture-gradient (PPFG) plots.

Run from this folder:
    python -m pip install -r requirements.txt
    python plot_synthetic_wells.py
    python -m unittest discover -p "test_*.py"

Input data
----------
synthetic_reference_wells.csv contains one row per well and depth sample:
    well_id: well identifier, for example SYN-01.
    tvd_ss_m: true vertical depth below mean sea level (TVDMSL), in metres.
    depth_below_seabed_m: sediment depth, in metres; zero at the seabed.
    formation: formation name used to mark boundaries on the combined plot.
    rhob_g_cm3: bulk density, in g/cm3.
    dt_us_ft: sonic transit time (DT), in microseconds per foot.
    res_ohmm: optional resistivity, in ohm.m; retained but not used by sonic Eaton.
No normal trends or calculated pressures are required in the input.

Workflow
--------
1. Read and validate the logs with read_wells. Check each well's depth datum
   and sampling sequence independently; wells may have different depths,
   sampling intervals and formation picks.
2. Select an NCT interval separately for each well with select_nct_window.
   The selector fits the shallow 500 m as an initial baseline, detects a
   persistent positive sonic departure from that baseline and ends the NCT
   window 100 m above the departure. It selects no more than 1500 m below
   seabed. If no departure is detected, it uses the available interval up to
   that cap and warns for review. A departure that leaves too little fit data
   is an error requiring review. This is a heuristic, not proof that the
   selected interval is normally pressured.
3. Fit ln(DT) against sediment depth in the selected interval with
   fit_sonic_nct, then extrapolate the exponential trend through the well.
   Normal compaction is represented by decreasing DT with increasing depth.
4. In calculate_pressures, compute hydrostatic pressure from fluid density
   and total TVDMSL. Integrate the density log below the seabed and add the
   seawater load to obtain overburden pressure (vertical stress, Sv).
5. Calculate pore pressure (PP) with Eaton sonic:
       PP = Sv - (Sv - hydrostatic) * (DT_normal / DT_measured)**n
   A slower sonic response than the normal trend produces higher PP in
   this model. The exponent n is EATON_EXPONENT, currently 3.
6. Calculate fracture pressure (Pf) with Matthews-Kelly:
       Pf = PP + Ki * (Sv - PP)
   Ki is MK_KI, currently 0.6. Convert pressures to equivalent SG using
   pressure_bar / (BAR_PER_SG_M * tvd_ss_m).
7. Draw the target-well four-track plot and the combined reference-well
   plot. Export calculated curves and fitted parameters separately from
   the raw input. main coordinates these steps.

Units and interpretation assumptions
-----------------------------------
All pressures are gauge pressures in bar. Equivalent SG is referenced to
sea level, including the water column; it is not a local pressure derivative.
BAR_PER_SG_M = 0.0980665 converts SG times metres to bar. Density in g/cm3
has the same numerical value as SG for this calculation.

Automatic NCT selection is based on sonic alone. It assumes the upper 500 m
below seabed are normally compacting and looks for a sustained positive log-DT
residual; lithology, GR, resistivity, drilling events and pressure tests are
not used to confirm the choice. Review the saved selection diagnostics and
warnings, especially for new wells. The code assumes the fitted compaction
relationship applies at greater depths; formation names do not trigger
separate fits or shale filtering.
WATER_DENSITY_SG = 1.03 represents both seawater and formation water.
Ki is fixed, not calibrated to LOT/FIT measurements. PP is not forced to
target values or clipped to hydrostatic pressure. The combined min-max
envelopes describe the spread between wells, not probability intervals.
For differently sampled wells, the envelope is interpolated on the coarsest
median sample spacing over their common depth overlap; individual curves
retain their original samples.

No logs are generated, smoothed or silently repaired, and no generator
parameters or stored pressure curves are used. The NumPy equations retain
the original synthetic workflow's reference implementation, including
right-endpoint density integration. PyGeoPressure and the original
synthetic_well folder are not needed.

Outputs
-------
The script saves these plots beside the input CSV:
    SYN-01-density-sonic-pressure.png
    reference-well-combined.png
Calculated data and model settings are saved separately:
    derived/pressure_results.csv
    derived/model_parameters.json
Rerunning overwrites these outputs but never changes the input CSV.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


FOLDER = Path(__file__).resolve().parent
CSV_FILE = FOLDER / "synthetic_reference_wells.csv"
PREFERRED_TARGET_WELL = "SYN-01"
WELL_COLORS = ("navy", "darkorange", "seagreen", "firebrick")
NUMERIC_COLUMNS = (
    "tvd_ss_m", "depth_below_seabed_m", "rhob_g_cm3", "dt_us_ft", "res_ohmm",
)
REQUIRED_NUMERIC_COLUMNS = (
    "tvd_ss_m", "depth_below_seabed_m", "rhob_g_cm3", "dt_us_ft",
)
INPUT_COLUMNS = (
    "well_id", "tvd_ss_m", "depth_below_seabed_m", "formation",
    "rhob_g_cm3", "dt_us_ft", "res_ohmm",
)
REQUIRED_INPUT_COLUMNS = tuple(column for column in INPUT_COLUMNS if column != "res_ohmm")
BAR_PER_SG_M = 0.0980665
WATER_DENSITY_SG = 1.03
NCT_BASELINE_M = 500.
NCT_MAX_FIT_M = 1500.
NCT_MIN_FIT_M = 500.
NCT_BUFFER_BEFORE_DEPARTURE_M = 100.
NCT_RESIDUAL_WINDOW_M = 50.
NCT_DEPARTURE_PERSISTENCE_M = 100.
NCT_MIN_LOG_RESIDUAL = 0.005
NCT_NOISE_MULTIPLIER = 3.
NCT_MIN_WINDOW_SAMPLES = 3
EATON_EXPONENT = 3.
MK_KI = 0.6


def read_wells(path: Path) -> pd.DataFrame:
    """Load log-only input and check the assumptions needed by the workflow.

    Convert required numeric columns to numbers and reject missing/non-finite
    values, non-positive log values and duplicate depths. Sort rows by well
    ID and increasing TVDMSL. For each well independently, require depths
    below seabed to start at zero and increase, with TVDMSL minus sediment
    depth equal to a constant positive seabed TVD. Different wells may have
    different seabed depths, coverage, sample spacing and formation picks.
    Blank formation names are accepted and simply do not create plot markers.

    These checks establish structural consistency; they are not geological
    log-quality interpretation. The required density and sonic curves must
    be complete and positive for the current pressure workflow. Resistivity is
    optional because it is not used in the pressure equations; missing values
    are retained as NaN.

    Args:
        path: CSV containing REQUIRED_INPUT_COLUMNS. A resistivity column is
            optional; unrelated extra columns are ignored.

    Returns:
        A sorted DataFrame containing only INPUT_COLUMNS. Extra columns,
        including previously calculated pressures, are discarded from this
        returned table. The source file and retained log values are unchanged.

    Raises:
        ValueError: Required data are missing, invalid or inconsistent across
            wells. No samples are silently dropped or interpolated.
        OSError: The input file cannot be read.
    """
    wells = pd.read_csv(path, dtype={"well_id": str, "formation": str})
    missing = sorted(set(REQUIRED_INPUT_COLUMNS) - set(wells.columns))
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))
    if "res_ohmm" not in wells:
        wells["res_ohmm"] = np.nan
    if wells.empty or wells.well_id.isna().any():
        raise ValueError("CSV must contain samples with well IDs.")
    wells["formation"] = wells.formation.fillna("").astype(str)
    for column in NUMERIC_COLUMNS:
        wells[column] = pd.to_numeric(wells[column], errors="raise")
    if not np.isfinite(wells[list(REQUIRED_NUMERIC_COLUMNS)].to_numpy(dtype=float)).all():
        raise ValueError("Raw log columns must contain only finite values.")
    if (wells[["rhob_g_cm3", "dt_us_ft"]] <= 0.).any().any():
        raise ValueError("Density and sonic transit time must be positive.")
    available_resistivity = wells.res_ohmm.notna()
    if (wells.loc[available_resistivity, "res_ohmm"] <= 0.).any():
        raise ValueError("Available resistivity values must be positive.")
    if wells.duplicated(["well_id", "tvd_ss_m"]).any():
        raise ValueError("CSV has duplicate depths within a well.")

    wells = wells.sort_values(["well_id", "tvd_ss_m"]).reset_index(drop=True)
    for well_id, well in wells.groupby("well_id", sort=True):
        if len(well) < 2 or np.any(np.diff(well.tvd_ss_m.to_numpy()) <= 0.):
            raise ValueError(f"{well_id}: each well needs at least two increasing TVDMSL samples.")
        sediment_depth = well.depth_below_seabed_m.to_numpy()
        seabed = float(well.tvd_ss_m.iloc[0])
        if (seabed <= 0. or abs(sediment_depth[0]) > 1e-6
                or np.any(sediment_depth < 0.)
                or np.any(np.diff(sediment_depth) <= 0.)
                or not np.allclose(well.tvd_ss_m.to_numpy() - sediment_depth, seabed,
                                   rtol=0., atol=1e-6)):
            raise ValueError(f"{well_id}: TVDMSL and sediment depths must consistently reference its seabed.")
    return wells[list(INPUT_COLUMNS)]


def fit_sonic_nct(well: pd.DataFrame, fit_window: tuple[float, float]) -> dict:
    """Estimate one well's normal compaction trend from its shallow sonic log.

    Select samples by TVDMSL within the inclusive fit_window, then fit:
        ln(DT_us_ft) = intercept + slope * depth_below_seabed_m
    using ordinary least squares. The NCT at any sediment depth d is
    exp(intercept + slope * d). A negative slope represents increasing
    acoustic velocity (decreasing transit time) with normal compaction.

    Args:
        well: One non-empty well from read_wells, with validated positive DT.
        fit_window: (top, base) in metres TVDMSL, interpreted as normally
            pressured. Window selection uses TVDMSL; regression uses depth
            below seabed. No generator trend parameters are consulted.

    Returns:
        A dictionary with well_id, fitted sample count, fit_window_tvd_m,
        ln_dt_intercept, slope_per_m and r_squared. The intercept is
        ln(DT in us/ft) at the seabed; R-squared measures fit quality in
        log-DT space, not confidence in the resulting pressure interpretation.

    Raises:
        ValueError: The window contains fewer than five distinct depths, or
            the fitted trend is non-finite, non-decreasing or has no variation.
    """
    selected = well.loc[well.tvd_ss_m.between(*fit_window)]
    well_id = str(well.well_id.iloc[0])
    if len(selected) < 5 or selected.depth_below_seabed_m.nunique() < 5:
        raise ValueError(f"{well_id}: NCT fitting needs at least five depths in {fit_window} TVDMSL.")
    x = selected.depth_below_seabed_m.to_numpy()
    y = np.log(selected.dt_us_ft.to_numpy())
    slope, intercept = np.polyfit(x, y, 1)
    total_variation = float(np.sum((y - y.mean()) ** 2))
    if not np.isfinite([slope, intercept]).all() or slope >= 0. or total_variation <= 0.:
        raise ValueError(f"{well_id}: NCT sonic must decrease with depth in the fit interval.")
    residuals = y - (intercept + slope * x)
    return {"well_id": well_id, "samples": len(selected), "fit_window_tvd_m": list(fit_window),
            "ln_dt_intercept": float(intercept), "slope_per_m": float(slope),
            "r_squared": float(1. - np.sum(residuals ** 2) / total_variation)}


def select_nct_window(well: pd.DataFrame) -> dict:
    """Choose a candidate normal-compaction interval using a sonic-only rule.

    The selector assumes that the first NCT_BASELINE_M of sediment below the
    seabed are normally compacting. It fits ln(DT) versus sediment depth over
    that anchor, predicts the trend down the well, then calculates residuals
    ln(DT_measured) - ln(DT_predicted). Positive residuals mean measured DT is
    slower than the shallow normal trend. A centered depth-window median
    suppresses isolated spikes. The first run that remains above a noise-based
    threshold for NCT_DEPARTURE_PERSISTENCE_M is treated as a possible
    departure from normal compaction.

    The candidate NCT fit ends NCT_BUFFER_BEFORE_DEPARTURE_M above that
    departure and is capped at NCT_MAX_FIT_M below seabed. If there is no
    detected departure, the available interval up to that cap is selected and
    explicitly flagged for review; that does not prove the well is normal.
    If detection leaves less than NCT_MIN_FIT_M for a stable trend fit, the
    function fails instead of inventing a window. This transparent heuristic
    uses neither lithology nor GR, resistivity, drilling events or pressures.

    Args:
        well: One sorted, validated well with positive sonic values.

    Returns:
        A dictionary containing the chosen inclusive fit_window_tvd_m,
        observed departure depth (or None), baseline noise estimate,
        residual threshold and a status/review note for the run report.

    Raises:
        ValueError: The well is too short to establish the shallow anchor or
            the detected departure leaves too little NCT fit interval.
    """
    well_id = str(well.well_id.iloc[0])
    seabed = float(well.tvd_ss_m.iloc[0])
    depth = well.depth_below_seabed_m.to_numpy(dtype=float)
    log_dt = np.log(well.dt_us_ft.to_numpy(dtype=float))
    anchor = depth <= NCT_BASELINE_M
    if anchor.sum() < 5 or np.ptp(depth[anchor]) < NCT_MIN_FIT_M * .8:
        raise ValueError(f"{well_id}: at least {NCT_MIN_FIT_M:g} m of shallow sonic is needed to select an NCT.")

    anchor_depth, anchor_log_dt = depth[anchor], log_dt[anchor]
    baseline_slope, baseline_intercept = np.polyfit(anchor_depth, anchor_log_dt, 1)
    if not np.isfinite([baseline_slope, baseline_intercept]).all() or baseline_slope >= 0.:
        raise ValueError(
            f"{well_id}: shallow sonic must decrease with depth to establish a "
            "normal-compaction trend.")

    anchor_residual = anchor_log_dt - (baseline_intercept + baseline_slope * anchor_depth)
    residual_center = float(np.median(anchor_residual))
    baseline_noise = float(1.4826 * np.median(np.abs(anchor_residual - residual_center)))
    threshold = max(NCT_MIN_LOG_RESIDUAL, NCT_NOISE_MULTIPLIER * baseline_noise)
    residual = log_dt - (baseline_intercept + baseline_slope * depth)

    smoothed = np.full(residual.shape, np.nan)
    for i, sample_depth in enumerate(depth):
        left = np.searchsorted(depth, sample_depth - NCT_RESIDUAL_WINDOW_M / 2.)
        right = np.searchsorted(depth, sample_depth + NCT_RESIDUAL_WINDOW_M / 2., side="right")
        if right - left >= NCT_MIN_WINDOW_SAMPLES:
            smoothed[i] = np.median(residual[left:right])
    above = np.isfinite(smoothed) & (smoothed > threshold)
    starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    ends = np.flatnonzero(above & ~np.r_[above[1:], False])
    departure_index = next(
        (start for start, end in zip(starts, ends)
         if depth[end] - depth[start] >= NCT_DEPARTURE_PERSISTENCE_M),
        None)

    if departure_index is None:
        fit_end = min(NCT_MAX_FIT_M, float(depth[-1]))
        status = "no_persistent_sonic_departure_detected_review_nct"
        note = ("No sustained positive sonic residual detected. The capped interval is a candidate only; "
                "review normally pressured interval before relying on extrapolation.")
        departure_tvd_m = None
    else:
        departure_depth = float(depth[departure_index])
        fit_end = min(NCT_MAX_FIT_M, departure_depth - NCT_BUFFER_BEFORE_DEPARTURE_M)
        status = "sonic_departure_detected_review_interpretation"
        note = ("A sustained sonic departure was detected; its cause may be pressure, lithology or data quality. "
                "Review against geological and drilling evidence.")
        departure_tvd_m = float(well.tvd_ss_m.iloc[departure_index])

    if fit_end < NCT_MIN_FIT_M or fit_end > depth[-1]:
        raise ValueError(
            f"{well_id}: automatic NCT selection leaves {fit_end:.0f} m, "
            f"below the {NCT_MIN_FIT_M:.0f} m minimum; manual review is required.")
    fit_window = [seabed, seabed + fit_end]
    return {"fit_window_tvd_m": fit_window, "detected_departure_tvd_m": departure_tvd_m,
            "baseline_depth_m": NCT_BASELINE_M, "baseline_noise_log_dt": baseline_noise,
            "departure_threshold_log_dt": threshold, "selection_status": status,
            "review_note": note}


def calculate_pressures(logs: pd.DataFrame,
                        fit_window: tuple[float, float] | None = None
                        ) -> tuple[pd.DataFrame, dict]:
    """Fit the NCT and calculate hydrostatic, overburden, PP and FG per well.

    For each well, copy only its raw input columns. If fit_window is omitted,
    select_nct_window independently picks an NCT interval and records the
    sonic-departure diagnostic; an explicit interval overrides this heuristic
    for controlled comparisons. Fit the NCT and evaluate it at every logged
    depth. With c = BAR_PER_SG_M,
    rho_w = WATER_DENSITY_SG, z = TVDMSL and z[0] = seabed depth:
        hydrostatic[i] = c * rho_w * z[i]
        Sv[0] = hydrostatic[0]
        Sv[i] = Sv[i-1] + c * rho[i] * (z[i] - z[i-1])
    The deeper sample's density represents each sediment interval
    (right-endpoint integration). The first overburden value includes only
    seawater, not rock density.

    Apply sonic Eaton with the fitted DT_normal and measured DT to calculate
    PP, then Matthews-Kelly to calculate fracture pressure, as defined in the
    module workflow. Divide each pressure by c * z to obtain equivalent SG.
    At the seabed, all pressures equal the water-column pressure. Below it,
    the pressure ordering is checked, but PP is not floored to hydrostatic.
    Resistivity is carried through unchanged and does not enter these equations.

    Args:
        logs: Validated raw-log DataFrame returned by read_wells.
        fit_window: Optional inclusive (top, base) NCT interval in metres
            TVDMSL. When omitted, the sonic-only selector chooses a different
            interval for each well. When provided, apply this same window to
            each well; use this override for experiments, not automatic runs.

    Returns:
        (results, parameters). results preserves the raw input columns and
        adds rhob_sg, dt_normal_us_ft and pressure pairs:
        hydrostatic_bar/hydrostatic_sg, overburden_bar/overburden_sg,
        pp_eaton_bar/pp_sg, and fg_bar/fg_sg. parameters records the fit
        per-well fit windows, sonic-departure diagnostics, NCT coefficients
        and fit statistics, fluid density, Eaton exponent and Ki.
        Neither the input DataFrame nor any file is modified.

    Raises:
        ValueError: No wells are supplied, NCT fitting fails, results are
            non-finite, or 0 <= PP <= fracture pressure <= Sv is violated.
    """
    results, fits = [], []
    for well_id, raw in logs.groupby("well_id", sort=True):
        well = raw[list(INPUT_COLUMNS)].sort_values("tvd_ss_m").copy()
        z = well.tvd_ss_m.to_numpy()
        rho = well.rhob_g_cm3.to_numpy()
        selection = select_nct_window(well) if fit_window is None else {
            "fit_window_tvd_m": list(fit_window),
            "detected_departure_tvd_m": None,
            "baseline_depth_m": None,
            "baseline_noise_log_dt": None,
            "departure_threshold_log_dt": None,
            "selection_status": "manual_fit_window",
            "review_note": "An explicit NCT fit interval was supplied; verify it is normally pressured.",
        }
        nct = fit_sonic_nct(well, tuple(selection["fit_window_tvd_m"]))
        nct.update({key: value for key, value in selection.items() if key != "fit_window_tvd_m"})
        normal_dt = np.exp(nct["ln_dt_intercept"] + nct["slope_per_m"] * well.depth_below_seabed_m)
        hydrostatic = WATER_DENSITY_SG * BAR_PER_SG_M * z
        overburden = hydrostatic[0] + np.r_[0., np.cumsum(rho[1:] * np.diff(z) * BAR_PER_SG_M)]
        pp = overburden - (overburden - hydrostatic) * (normal_dt / well.dt_us_ft) ** EATON_EXPONENT
        fracture = pp + MK_KI * (overburden - pp)
        if not np.isfinite(np.column_stack((normal_dt, overburden, pp, fracture))).all():
            raise ValueError(f"{well_id}: pressure calculation produced non-finite results.")
        if (pp < 0.).any() or (pp > fracture).any() or (fracture > overburden).any():
            raise ValueError(f"{well_id}: expected 0 <= pore pressure <= fracture <= overburden.")
        well["rhob_sg"] = rho
        well["dt_normal_us_ft"] = normal_dt
        for bar_column, sg_column, values in (
                ("hydrostatic_bar", "hydrostatic_sg", hydrostatic),
                ("overburden_bar", "overburden_sg", overburden),
                ("pp_eaton_bar", "pp_sg", pp),
                ("fg_bar", "fg_sg", fracture)):
            well[bar_column] = values
            well[sg_column] = values / (BAR_PER_SG_M * z)
        results.append(well)
        fits.append(nct)
    if not results:
        raise ValueError("No wells available for pressure calculation.")
    parameters = {"nct_method": "sonic-departure heuristic, followed by log-linear sonic fit",
                  "nct_by_well": fits,
                  "water_density_sg": WATER_DENSITY_SG, "eaton_exponent": EATON_EXPONENT,
                  "matthews_kelly_ki": MK_KI}
    return pd.concat(results, ignore_index=True), parameters


def plot_well(well: pd.DataFrame, destination: Path) -> None:
    """Save the target well's four-track diagnostic and PPFG plot.

    Tracks show (1) bulk density in SG, (2) measured sonic and fitted NCT in
    us/ft, (3) hydrostatic, overburden, pore and fracture pressures in bar,
    and (4) the same pressures as equivalent SG. All share a downward-positive
    TVDMSL axis starting at sea level. Logged curves start at the seabed;
    only the hydrostatic curve is extended through the water column.

    A dashed horizontal line marks the seabed. A dotted line marks the last
    sample before calculated PP first exceeds hydrostatic by 0.0001 bar.
    That tolerance avoids highlighting tiny log-rounding/fit residuals; the
    marker is illustrative, not an independently determined pressure onset.
    If the first sample already exceeds the threshold, it is marked instead;
    if no sample exceeds it, the onset line is omitted.

    Args:
        well: One depth-sorted well from calculate_pressures, including its
            fitted NCT and calculated pressures. No pressures are refitted here.
        destination: Output PNG path; its parent directory must exist.

    Returns:
        None. Saves a 150-dpi figure and closes it without opening a GUI.
    """
    fig, axes = plt.subplots(1, 4, figsize=(14, 8), sharey=True)
    z = well.tvd_ss_m.to_numpy()
    seabed = float(z[0])
    sample_spacing = float(np.median(np.diff(z)))
    water_z = np.linspace(0., seabed, max(2, int(np.ceil(seabed / sample_spacing)) + 1))[:-1]
    full_z = np.concatenate((water_z, z))
    water_bar = well.hydrostatic_bar.iloc[0] * water_z / seabed
    water_sg = np.full(water_z.shape, well.hydrostatic_sg.iloc[0])
    water_sg[0] = np.nan  # Equivalent density is undefined at zero depth.

    axes[0].plot(well.rhob_sg, z, color="saddlebrown", lw=1)
    axes[0].set_ylabel("TVDMSL (m)")
    axes[1].plot(well.dt_us_ft, z, label="Sonic", color="teal", lw=1)
    axes[1].plot(well.dt_normal_us_ft, z, "--", label="Normal trend (fitted)", color="black")
    for ax, water, suffix in ((axes[2], water_bar, "bar"), (axes[3], water_sg, "sg")):
        ax.plot(well["overburden_" + suffix], z, label="Overburden", color="saddlebrown")
        ax.plot(np.concatenate((water, well["hydrostatic_" + suffix])), full_z, "--",
                label="Hydrostatic", color="steelblue")
        ax.plot(well["pp_eaton_bar" if suffix == "bar" else "pp_sg"], z,
                label=f"Pore pressure (Eaton n = {EATON_EXPONENT:g})", color="navy", lw=1)
        ax.plot(well["fg_" + suffix], z, label=f"Fracture (M&K, Ki = {MK_KI:g})",
                color="crimson", lw=1)

    above_hydrostatic = np.flatnonzero(
        (well.pp_eaton_bar - well.hydrostatic_bar).to_numpy() > 1e-4)
    for ax, title, xlabel in zip(
            axes,
            ("Bulk density", "Sonic transit time", "Pressure", "Equivalent mud density"),
            ("SG", "us/ft", "bar", "SG")):
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel)
        ax.axhline(seabed, ls="--", lw=1, color="dimgray")
        if above_hydrostatic.size:
            ax.axhline(z[max(int(above_hydrostatic[0]) - 1, 0)], ls=":", lw=1, color="dimgray")
        ax.grid(alpha=0.2)
    for ax in axes[1:]:
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylim(z[-1], 0.)
    well_id = well.well_id.iloc[0]
    fig.suptitle("Synthetic One" if well_id == "SYN-01" else well_id)
    fig.tight_layout(rect=(0., 0., 1., 0.95))
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_reference_combined(wells: pd.DataFrame, destination: Path) -> None:
    """Save all wells' overburden, pore-pressure and fracture-SG curves together.

    Plot each well at its own original sample depths. For shading only, linearly
    interpolate its equivalent-SG curves onto the coarsest median sample grid
    over the depth range shared by all wells. This avoids extrapolation and
    keeps envelope computation manageable when sample intervals differ.
    The envelope is the pointwise minimum-to-maximum range of the wells; it is
    scenario spread, not a probability interval or parameter uncertainty.

    Draw a dashed line at each well's seabed and dotted lines at every
    non-empty formation change in the common depth range. If wells do not
    overlap in depth, plot their individual curves and omit the envelopes.

    Args:
        wells: Non-empty multi-well result from calculate_pressures.
        destination: Output PNG path; its parent directory must exist.

    Returns:
        None. Saves a single-track 150-dpi figure and closes it.
    """
    groups = list(wells.groupby("well_id", sort=True))
    columns = ("overburden_sg", "fg_sg", "pp_sg")
    top = max(float(well.tvd_ss_m.iloc[0]) for _, well in groups)
    base = min(float(well.tvd_ss_m.iloc[-1]) for _, well in groups)
    common_z = np.array([], dtype=float)
    matrices = []
    if base > top:
        spacing = max(float(np.median(np.diff(well.tvd_ss_m.to_numpy()))) for _, well in groups)
        common_z = np.arange(top, base, spacing)
        if common_z.size == 0 or common_z[-1] < base:
            common_z = np.r_[common_z, base]
        matrices = [np.vstack([
            np.interp(common_z, well.tvd_ss_m.to_numpy(), well[column].to_numpy())
            for _, well in groups]) for column in columns]
    fig, ax = plt.subplots(figsize=(7, 8))
    if matrices:
        label_index = len(common_z) // 2
        for matrix, shade, name, label_right in zip(
                matrices, ("tan", "mistyrose", "lightsteelblue"),
                ("Overburden", "Fracture gradient", "Pore pressure"), (True, False, True)):
            ax.fill_betweenx(common_z, matrix.min(axis=0), matrix.max(axis=0), color=shade,
                             alpha=0.6, label=name + " min-max envelope")
            if label_right:
                ax.text(matrix[:, label_index].max() + 0.02, common_z[label_index], name,
                        va="center", fontsize=9)
            else:
                ax.text(matrix[:, label_index].min() - 0.02, common_z[label_index], name,
                        va="center", ha="right", fontsize=9)
    else:
        ax.text(.5, .5, "No shared depth coverage; envelopes omitted.",
                transform=ax.transAxes, ha="center", va="center", color="dimgray")
    for i, (well_id, _) in enumerate(groups):
        color = WELL_COLORS[i % len(WELL_COLORS)]
        well = groups[i][1]
        z = well.tvd_ss_m.to_numpy()
        for j, column in enumerate(columns):
            ax.plot(well[column], z, color=color, lw=1.2, label=well_id if j == 0 else None)
        ax.axhline(z[0], ls="--", lw=.8, color=color, alpha=.7)
        formation = well.formation.to_numpy()
        changes = np.flatnonzero((formation[1:] != formation[:-1])
                                 & (formation[1:] != "") & (formation[:-1] != "")) + 1
        for change in changes:
            depth = z[change]
            if not common_z.size or common_z[0] <= depth <= common_z[-1]:
                ax.axhline(depth, ls=":", lw=.7, color="gray", alpha=.55)
    ax.set_title("Overburden, pore pressure and fracture gradient")
    ax.set_xlabel("Equivalent mud density (SG)")
    ax.set_ylabel("TVDMSL (m)")
    shallowest = min(float(well.tvd_ss_m.iloc[0]) for _, well in groups)
    deepest = max(float(well.tvd_ss_m.iloc[-1]) for _, well in groups)
    ax.set_ylim(deepest, max(0., shallowest - 50.))
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run the complete log-to-PPFG workflow with the module's current settings.

    Read CSV_FILE, call calculate_pressures, select TARGET_WELL for the
    four-track plot, and plot all wells together for comparison. Create the
    derived folder if needed, then save pressure_results.csv and
    model_parameters.json so the computed curves and fitting choices can be
    inspected independently of the figures.

    Paths are relative to this script's folder, not the terminal's working
    directory. Existing plots and calculated-result files are overwritten;
    the raw CSV is never overwritten. Errors from reading, validation,
    calculation or saving are allowed to propagate rather than reported as
    successful runs.

    Returns:
        None. Writes plots/results and prints a short completion summary.

    Raises:
        ValueError: TARGET_WELL is absent, or data validation/calculation fails.
        OSError: An input cannot be read or an output cannot be written.
    """
    logs = read_wells(CSV_FILE)
    wells, parameters = calculate_pressures(logs)
    target_id = (PREFERRED_TARGET_WELL if PREFERRED_TARGET_WELL in set(wells.well_id)
                 else sorted(wells.well_id.unique())[0])
    if target_id != PREFERRED_TARGET_WELL:
        print(f"Preferred target {PREFERRED_TARGET_WELL} not found; using {target_id} for the individual plot.")
    target = wells.loc[wells.well_id == target_id]
    safe_target_id = "".join(char if char.isalnum() or char in "-_" else "_" for char in target_id)
    single_plot = FOLDER / f"{safe_target_id}-density-sonic-pressure.png"
    combined_plot = FOLDER / "reference-well-combined.png"
    plot_well(target, single_plot)
    plot_reference_combined(wells, combined_plot)
    derived = FOLDER / "derived"
    derived.mkdir(exist_ok=True)
    wells.to_csv(derived / "pressure_results.csv", index=False, float_format="%.6f")
    (derived / "model_parameters.json").write_text(json.dumps(parameters, indent=2, allow_nan=False))
    print(f"Calculated pressures from {len(logs)} raw log samples in {logs.well_id.nunique()} wells.")
    for fit in parameters["nct_by_well"]:
        window = fit["fit_window_tvd_m"]
        print(f"{fit['well_id']} NCT window: {window[0]:.0f}-{window[1]:.0f} m TVDMSL; "
              f"R2={fit['r_squared']:.3f}; {fit['selection_status']}.")
        if fit["selection_status"] != "sonic_departure_detected_review_interpretation":
            print(f"Review: {fit['well_id']}: {fit['review_note']}")
    print(f"Saved {single_plot.name}, {combined_plot.name} and results in {derived.name}. Input CSV unchanged.")


if __name__ == "__main__":
    main()
