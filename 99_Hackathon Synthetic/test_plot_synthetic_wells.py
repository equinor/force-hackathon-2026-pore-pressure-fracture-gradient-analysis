"""Check the synthetic raw-log-to-PPFG calculation and plotting workflow.

Run from this folder:
    python -m unittest discover -p "test_*.py"

The suite covers three levels of behaviour:
1. CsvPlotTests uses the supplied log-only CSV to check validation, automatic
   target selection, curve plotting, envelopes and saved output files.
2. NctSelectionTests checks sonic-based fit-window selection, departure
   diagnostics and safe failure when no defensible interval is available.
3. PressureCalculationTests constructs a small analytic shale example to
   check the fitted normal compaction trend (NCT), hydrostatic pressure,
   overburden integration, Eaton pore pressure (PP) and Matthews-Kelly
   fracture pressure (the pressure underlying the FG curve).

The calculation tests derive expected answers from a constant-density
column and a known sonic relationship, rather than reading stored pressure
results or importing the original synthetic-data generator. They also
change the input logs to check that pressures really are recalculated.

Test CSVs and exported results are written into temporary directories and
removed afterwards. Most plot tests inspect Matplotlib curve coordinates
without saving images; the end-to-end test also writes actual PNGs.
The supplied CSV and the workflow's existing outputs are not overwritten.

Coverage boundaries
-------------------
The workflow accepts different per-well depth grids, coverage, seabed depths,
formation picks and missing resistivity. Required columns and units are still
fixed; arbitrary schemas/units, LAS files and missing density or sonic are
not supported by this suite.
When extending data support, add a small representative input fixture and
its expected behaviour; do not merely remove the existing safety checks.
Passing these tests verifies software behaviour, not geological validity
for a new well or calibration of the fracture model against field tests.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

import plot_synthetic_wells as p


class CsvPlotTests(unittest.TestCase):
    """Exercise loading, plotting and export using the supplied synthetic CSV.

    These tests connect the workflow stages: raw logs are read, pressures
    are calculated, and the plotted/exported values must match those results.
    They also cover per-well selection diagnostics and differing well
    metadata/depth coverage.
    """

    @classmethod
    def setUpClass(cls):
        """Load the raw CSV and calculate shared results once for this class.

        Keep raw logs, calculated wells, model parameters and the SYN-01
        subset separate so tests can distinguish inputs from derived values.
        """
        cls.logs = p.read_wells(p.CSV_FILE)
        cls.wells, cls.parameters = p.calculate_pressures(cls.logs)
        cls.target = cls.wells.loc[cls.wells.well_id == "SYN-01"]

    def read_temporary_csv(self, frame):
        """Run the production CSV reader against an isolated test file.

        Args:
            frame: Valid or deliberately invalid input rows to serialize.

        Returns:
            The validated DataFrame from read_wells. Reader exceptions
            propagate so individual tests can assert the expected failures.
            The temporary CSV is removed whether reading succeeds or fails.
        """
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wells.csv"
            frame.to_csv(path, index=False)
            return p.read_wells(path)

    def test_input_is_log_only_and_load_preserves_values(self):
        """Check the raw-input contract and sorting without modifying log values.

        Require exactly the documented input columns in the supplied CSV.
        Shuffle its rows in a temporary copy, reload them, and compare with
        the original sorted data. Also verify the source file is unchanged.
        """
        raw = pd.read_csv(p.CSV_FILE)
        self.assertEqual(list(raw.columns), list(p.INPUT_COLUMNS))
        before = p.CSV_FILE.read_bytes()
        loaded = self.read_temporary_csv(raw.sample(frac=1., random_state=42))
        pd.testing.assert_frame_equal(
            loaded, raw.sort_values(["well_id", "tvd_ss_m"]).reset_index(drop=True))
        self.assertEqual(p.CSV_FILE.read_bytes(), before)

    def test_invalid_csv_fails_explicitly(self):
        """Reject missing logs, invalid values and inconsistent per-well depth datums.

        Different grids and formation picks are now supported. A broken
        TVDMSL-to-seabed relationship must still fail explicitly rather than
        silently shifting depths or producing misleading pressure values.
        """
        missing = self.logs.drop(columns="dt_us_ft")
        nonfinite = self.logs.copy()
        nonfinite.loc[0, "dt_us_ft"] = np.nan
        duplicate = pd.concat([self.logs, self.logs.iloc[:1]])
        wrong_datum = self.logs.copy()
        wrong_datum.loc[0, "depth_below_seabed_m"] = 1.
        inconsistent_datum = self.logs.copy()
        inconsistent_datum.loc[1, "depth_below_seabed_m"] += 1.
        zero_sonic = self.logs.copy()
        zero_sonic.loc[0, "dt_us_ft"] = 0.
        for frame, message in (
                (missing, "missing required columns"), (nonfinite, "finite"),
                (duplicate, "duplicate depths"),
                (wrong_datum, "consistently reference its seabed"),
                (inconsistent_datum, "consistently reference its seabed"),
                (zero_sonic, "must be positive")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.read_temporary_csv(frame)

    def test_optional_resistivity_different_grids_and_formations_are_supported(self):
        """Accept each well's distinct coverage, sampling, seabed and picks.

        Thin SYN-02 to a coarser grid, shift its seabed datum, give it
        different formation labels and remove the unused resistivity column.
        Read and calculate all wells, then verify the combined plot still
        produces envelopes over their shared depth interval.
        """
        varied = self.logs.loc[~((self.logs.well_id == "SYN-02")
                                 & ((self.logs.index % 2 == 0) | (self.logs.tvd_ss_m > 3200.)))].copy()
        syn02 = varied.well_id == "SYN-02"
        varied.loc[syn02, "tvd_ss_m"] += 20.
        varied.loc[syn02, "formation"] = "Alternative picks"
        varied = varied.drop(columns="res_ohmm")
        loaded = self.read_temporary_csv(varied)
        syn02_logs = loaded.loc[loaded.well_id == "SYN-02"]
        self.assertEqual(syn02_logs.tvd_ss_m.iloc[0], 320.)
        self.assertTrue(loaded.res_ohmm.isna().all())
        calculated, _ = p.calculate_pressures(loaded)
        self.assertEqual(calculated.well_id.nunique(), self.logs.well_id.nunique())

        with patch.object(Figure, "savefig"), patch.object(p.plt, "close"):
            p.plot_reference_combined(calculated, Path("unused.png"))
            fig = p.plt.gcf()
        try:
            ax = fig.axes[0]
            self.assertEqual(len(ax.collections), 3)
            self.assertEqual(
                len([line for line in ax.lines if line.get_label() in set(calculated.well_id)]),
                calculated.well_id.nunique())
        finally:
            p.plt.close(fig)

    def test_single_plot_uses_calculated_curves_and_preserves_depth_markers(self):
        """Check all four plot tracks against the calculated well data.

        Inspect curve coordinates directly: density, measured/fitted sonic,
        and the four pressure curves in bar and equivalent SG. Verify that
        hydrostatic extends to sea level, PP/FG lines are solid, and the
        supplied example retains its seabed, onset and total-depth markers.
        Saving and automatic closure are mocked only while inspecting the
        figure; the test then closes it explicitly.
        """
        with patch.object(Figure, "savefig"), patch.object(p.plt, "close"):
            p.plot_well(self.target, Path("unused.png"))
            fig = p.plt.gcf()
        try:
            self.assertEqual(len(fig.axes), 4)
            np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(), self.target.rhob_sg)
            np.testing.assert_array_equal(fig.axes[1].lines[0].get_xdata(), self.target.dt_us_ft)
            np.testing.assert_array_equal(fig.axes[1].lines[1].get_xdata(), self.target.dt_normal_us_ft)
            for ax, pp_column, suffix in (
                    (fig.axes[2], "pp_eaton_bar", "bar"), (fig.axes[3], "pp_sg", "sg")):
                ob, hydrostatic, pp, fg = ax.lines[:4]
                for curve, column in ((ob, "overburden_" + suffix), (pp, pp_column), (fg, "fg_" + suffix)):
                    np.testing.assert_array_equal(curve.get_xdata(), self.target[column])
                    np.testing.assert_array_equal(curve.get_ydata(), self.target.tvd_ss_m)
                water_end = np.searchsorted(hydrostatic.get_ydata(), 300.)
                np.testing.assert_array_equal(
                    hydrostatic.get_xdata()[water_end:], self.target["hydrostatic_" + suffix])
                self.assertEqual(hydrostatic.get_ydata()[0], 0.)
                self.assertEqual(pp.get_linestyle(), "-")
                self.assertEqual(fg.get_linestyle(), "-")
            for ax in fig.axes:
                self.assertEqual(ax.get_ylim(), (3800., 0.))
                self.assertEqual(list(ax.lines[-2].get_ydata()), [300., 300.])
                self.assertEqual(list(ax.lines[-1].get_ydata()), [2050., 2050.])
        finally:
            p.plt.close(fig)

    def test_combined_plot_uses_calculated_curves_and_envelopes(self):
        """Check well overlays and pointwise min-max bounds in the combined plot.

        Rename the wells to prove the plot reads IDs from its input rather
        than relying on the original generator's well list. Match every
        pressure curve to its calculated values and check envelope boundaries
        at representative depths against the wells' actual minima and maxima.
        """
        renamed = self.wells.copy()
        renamed["well_id"] = "CSV-" + renamed.well_id
        with patch.object(Figure, "savefig"), patch.object(p.plt, "close"):
            p.plot_reference_combined(renamed, Path("unused.png"))
            fig = p.plt.gcf()
        try:
            self.assertEqual(len(fig.axes), 1)
            ax = fig.axes[0]
            groups = list(renamed.groupby("well_id", sort=True))
            columns = ("overburden_sg", "fg_sg", "pp_sg")
            self.assertEqual(len(ax.collections), 3)
            for i, (well_id, well) in enumerate(groups):
                matched_curves = []
                for j, column in enumerate(columns):
                    matching_lines = [
                        line for line in ax.lines
                        if np.array_equal(line.get_xdata(), well[column].to_numpy())
                        and np.array_equal(line.get_ydata(), well.tvd_ss_m.to_numpy())
                    ]
                    self.assertTrue(matching_lines, f"{well_id} {column} curve is missing")
                    matched_curves.extend(matching_lines)
                labeled_well_curves = [
                    line for line in matched_curves if line.get_label() == well_id
                ]
                self.assertEqual(len(labeled_well_curves), 1)
            for collection, column in zip(ax.collections, columns):
                vertices = collection.get_paths()[0].vertices
                for depth in (1500., 3000., 3800.):
                    boundary = vertices[vertices[:, 1] == depth, 0]
                    values = renamed.loc[renamed.tvd_ss_m == depth, column]
                    self.assertAlmostEqual(boundary.min(), values.min())
                    self.assertAlmostEqual(boundary.max(), values.max())
        finally:
            p.plt.close(fig)

    def test_main_writes_both_pngs_without_changing_input(self):
        """Run the complete workflow in a temporary folder and inspect exports.

        Copy the raw CSV, redirect the workflow's paths, and call main.
        Require two PNG files, pressure results matching the calculations,
        and one NCT parameter record per well. A byte-for-byte comparison
        confirms that exporting results does not replace the raw input.
        """
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)
            csv = destination / p.CSV_FILE.name
            csv.write_bytes(p.CSV_FILE.read_bytes())
            before = csv.read_bytes()
            with patch.object(p, "FOLDER", destination), patch.object(p, "CSV_FILE", csv):
                p.main()
            self.assertEqual(csv.read_bytes(), before)
            for name in ("SYN-01-density-sonic-pressure.png", "reference-well-combined.png"):
                data = (destination / name).read_bytes()
                self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
            calculated = pd.read_csv(destination / "derived" / "pressure_results.csv")
            np.testing.assert_allclose(calculated.pp_eaton_bar, self.wells.pp_eaton_bar, atol=1e-6)
            parameters = json.loads((destination / "derived" / "model_parameters.json").read_text())
            self.assertEqual(len(parameters["nct_by_well"]), self.logs.well_id.nunique())

    def test_main_uses_first_available_well_when_preferred_target_is_absent(self):
        """Keep producing a single-well plot when SYN-01 is not in the CSV."""
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)
            csv = destination / p.CSV_FILE.name
            pd.read_csv(p.CSV_FILE).loc[lambda data: data.well_id != "SYN-01"].to_csv(csv, index=False)
            with patch.object(p, "FOLDER", destination), patch.object(p, "CSV_FILE", csv):
                p.main()
            self.assertTrue((destination / "SYN-02-density-sonic-pressure.png").exists())
            self.assertTrue((destination / "reference-well-combined.png").exists())


class PressureCalculationTests(unittest.TestCase):
    """Check pressure equations with a small independently defined log fixture.

    A uniform-density column makes the overburden answer analytic. A known
    exponential sonic trend, followed by a slower deep response, supplies
    both normal-pressure and overpressure cases without stored PP curves.
    """

    def setUp(self):
        """Create fresh logs for a shale well before each calculation test.

        Use a 300 m seabed and 2.0 g/cm3 rock density. Sonic follows
        DT_normal = 180 * exp(-0.0003 * sediment_depth) through the fit window,
        then increases by 10 percent below 1800 m TVDMSL. The normal trend is
        kept separately as the expected result, not supplied to the workflow.
        """
        z = np.arange(300., 2601., 100.)
        self.normal_dt = 180. * np.exp(-0.0003 * (z - 300.))
        self.logs = pd.DataFrame({
            "well_id": "FROM-LOGS", "tvd_ss_m": z, "depth_below_seabed_m": z - 300.,
            "formation": "Shale", "rhob_g_cm3": 2.,
            "dt_us_ft": self.normal_dt * np.where(z > 1800., 1.1, 1.),
            "res_ohmm": 1.,
        })

    def test_log_fit_water_column_integration_eaton_and_fracture(self):
        """Compare the full pressure chain with independently calculated answers.

        Recover the known NCT from the shallow logs, add the 1.03 SG water
        column to the uniform-density overburden, and evaluate the expected
        PP for the 10 percent sonic slowdown. Check Matthews-Kelly fracture
        pressure and the bar-to-SG conversion, and ensure calculation leaves
        the input DataFrame unchanged.
        """
        before = self.logs.copy()
        result, parameters = p.calculate_pressures(self.logs)
        pd.testing.assert_frame_equal(self.logs, before)
        np.testing.assert_allclose(result.dt_normal_us_ft, self.normal_dt, rtol=1e-12)
        z = self.logs.tvd_ss_m.to_numpy()
        hydrostatic = 0.0980665 * 1.03 * z
        overburden = 0.0980665 * (1.03 * 300. + 2. * (z - 300.))
        pp = np.where(z <= 1800., hydrostatic, overburden - (overburden - hydrostatic) / 1.1 ** 3)
        fracture = pp + .6 * (overburden - pp)
        for column, expected in (("hydrostatic_bar", hydrostatic), ("overburden_bar", overburden),
                                 ("pp_eaton_bar", pp), ("fg_bar", fracture)):
            np.testing.assert_allclose(result[column], expected, rtol=1e-12)
        np.testing.assert_allclose(result.pp_sg, pp / (0.0980665 * z))
        np.testing.assert_allclose(result.fg_sg, fracture / (0.0980665 * z))
        self.assertAlmostEqual(parameters["nct_by_well"][0]["slope_per_m"], -.0003)

    def test_log_changes_recalculate_pressures_and_stored_results_are_ignored(self):
        """Prove that raw sonic and density, not precomputed columns, drive PP.

        Increase deep sonic transit time while keeping the NCT fit interval
        unchanged: PP must rise even when fake NCT and pressure columns are
        present. Independently increase density: overburden and deep PP must
        rise. These cases guard against reverting to a plot-only workflow.
        """
        baseline, _ = p.calculate_pressures(self.logs)
        altered = self.logs.copy()
        deep = altered.tvd_ss_m > 1800.
        altered.loc[deep, "dt_us_ft"] *= 1.02
        altered["dt_normal_us_ft"] = 999.
        altered["pp_eaton_bar"] = -999.
        result, _ = p.calculate_pressures(altered)
        np.testing.assert_allclose(result.dt_normal_us_ft, self.normal_dt, rtol=1e-12)
        self.assertTrue((result.loc[deep, "pp_eaton_bar"] > baseline.loc[deep, "pp_eaton_bar"]).all())
        denser = self.logs.copy()
        denser["rhob_g_cm3"] += .1
        result, _ = p.calculate_pressures(denser)
        self.assertTrue((result.overburden_bar.iloc[1:] > baseline.overburden_bar.iloc[1:]).all())
        self.assertTrue((result.loc[deep, "pp_eaton_bar"] > baseline.loc[deep, "pp_eaton_bar"]).all())

    def test_invalid_normal_interval_fails_instead_of_using_generator_parameters(self):
        """Require a usable, physically compactive sonic fitting interval.

        Reject a window with too few samples and a log whose transit time
        increases with depth. The calculation must stop explicitly instead
        of substituting synthetic-generator coefficients or a default NCT.
        """
        with self.assertRaisesRegex(ValueError, "at least five depths"):
            p.calculate_pressures(self.logs, fit_window=(2200., 2300.))
        reversed_trend = self.logs.copy()
        reversed_trend["dt_us_ft"] = 100. + reversed_trend.depth_below_seabed_m * .01
        with self.assertRaisesRegex(ValueError, "must decrease"):
            p.calculate_pressures(reversed_trend)


class NctSelectionTests(unittest.TestCase):
    """Check that the shallow sonic baseline detects sustained departures."""

    @classmethod
    def setUpClass(cls):
        """Load the four synthetic log scenarios and their automatic NCT fits."""
        cls.logs = p.read_wells(p.CSV_FILE)
        cls.wells, cls.parameters = p.calculate_pressures(cls.logs)

    def test_each_detected_departure_caps_its_own_nct_window(self):
        """Use a per-well departure estimate and retain the pre-departure buffer."""
        self.assertEqual(len(self.parameters["nct_by_well"]), self.logs.well_id.nunique())
        for fit in self.parameters["nct_by_well"]:
            with self.subTest(well=fit["well_id"]):
                self.assertEqual(fit["selection_status"],
                                 "sonic_departure_detected_review_interpretation")
                self.assertIsNotNone(fit["detected_departure_tvd_m"])
                self.assertGreaterEqual(fit["samples"], 5)
                self.assertGreaterEqual(
                    fit["fit_window_tvd_m"][1] - fit["fit_window_tvd_m"][0],
                    p.NCT_MIN_FIT_M)
                self.assertLessEqual(
                    fit["fit_window_tvd_m"][1],
                    fit["detected_departure_tvd_m"] - p.NCT_BUFFER_BEFORE_DEPARTURE_M + 1e-9)
                self.assertIn("review", fit["review_note"].lower())

    def test_no_departure_is_reported_as_a_review_case(self):
        """Do not present a capped NCT fit as proof that the full well is normal."""
        well = self.logs.loc[self.logs.well_id == "SYN-01"].copy()
        well["dt_us_ft"] = 180. * np.exp(-0.0003 * well.depth_below_seabed_m)
        selection = p.select_nct_window(well)
        self.assertIsNone(selection["detected_departure_tvd_m"])
        self.assertEqual(selection["selection_status"],
                         "no_persistent_sonic_departure_detected_review_nct")
        self.assertIn("review", selection["review_note"].lower())

    def test_early_departure_that_leaves_short_fit_fails_for_review(self):
        """Fail closed when detected departure leaves less than the minimum NCT interval."""
        well = self.logs.loc[self.logs.well_id == "SYN-01"].copy()
        well.loc[well.depth_below_seabed_m > 550., "dt_us_ft"] *= 1.1
        with self.assertRaisesRegex(ValueError, "manual review"):
            p.select_nct_window(well)


if __name__ == "__main__":
    unittest.main()
