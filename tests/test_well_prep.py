import unittest

import numpy as np
import pandas as pd

from well_prep import config, normalize, resample_zone, survey, tops


class SurveyTests(unittest.TestCase):
    def test_vertical_well_tvd_equals_md_minus_kb(self):
        sv = survey.Survey(np.array([[0.0, 0.0, 0.0], [3000.0, 0.0, 0.0]]), "test", kb_m=25.0)
        np.testing.assert_allclose(sv.tvd_msl(np.array([100.0, 2500.0])), [75.0, 2475.0])

    def test_minimum_curvature_quarter_circle(self):
        radius = 1000.0
        md_end = radius * np.pi / 2
        sv = survey.Survey(np.array([[0.0, 0.0, 0.0], [md_end, 90.0, 0.0]]), "test", kb_m=0.0)
        # a 90 deg build at constant azimuth is a circular arc: TVD = R and horizontal displacement = R
        self.assertAlmostEqual(float(sv.tvd_rkb(md_end)), radius, delta=0.5)
        self.assertAlmostEqual(float(sv.offsets(md_end)[0]), radius, delta=0.5)

    def test_anchor_used_below_last_station(self):
        st = np.array([[0.0, 0.0, 0.0], [1000.0, 10.0, 0.0]])
        sv = survey.Survey(st, "test", kb_m=0.0, anchor=(2000.0, 1950.0))
        self.assertAlmostEqual(float(sv.tvd_rkb(2000.0)), 1950.0)
        self.assertAlmostEqual(float(sv.tvd_rkb(1500.0)), (float(sv.tvd_rkb(1000.0)) + 1950.0) / 2)

    @unittest.skipUnless(config.find_files("30/7-3", "WELL_PATH", "*DEV.ASC"), "data not available")
    def test_matches_delivered_tvd_column(self):
        col = survey.tigress_tvd_column(config.find_files("30/7-3", "WELL_PATH", "*DEV.ASC")[0])
        sv = survey.load_survey("30/7-3", 24.0)
        self.assertLess(float(np.abs(sv.tvd_rkb(col[:, 0]) - col[:, 1]).max()), 0.25)


class TopsAndQcTests(unittest.TestCase):
    def test_assign_zones_group_and_formation_at_same_depth(self):
        wt = pd.DataFrame({"unit": ["A GP", "A FM", "B FM"], "level": ["GROUP", "FORMATION", "FORMATION"],
                           "tvd_msl": [100.0, 100.0, 200.0]})
        zone, group, frac = tops.assign_zones(np.array([50.0, 150.0, 250.0]), wt)
        self.assertEqual(list(zone), ["ABOVE", "A FM", "B FM"])
        self.assertEqual(list(group), ["ABOVE", "A GP", "A GP"])
        self.assertAlmostEqual(float(frac[1]), 0.5)

    def test_flat_and_steel_detection(self):
        rng = np.random.default_rng(0)
        dt = 120 + rng.normal(0, 3, 400)
        dt[100:200] = np.linspace(100, 110, 100)  # interpolated straight line
        dt[250:350] = 57 + rng.normal(0, 0.5, 100)  # casing arrival
        flat, steel = normalize.flat_runs(dt, tol=0.02), normalize.steel_arrival(dt)
        self.assertTrue(flat[120:180].all())
        self.assertFalse(flat[:60].any())
        self.assertTrue(steel[270:330].all())
        self.assertFalse(steel[:200].any())


class ZoneResampleTests(unittest.TestCase):
    @staticmethod
    def _grid():
        z = np.arange(0, 100) + 0.5
        return pd.DataFrame({"well": "W", "tvd_msl": z, "tvd_bml": z - 10, "md_rkb": z, "GR_N": z, "f_casing": 0,
                             "zone": "A", "group": "A", "shale": True})

    def test_warp_maps_top_and_base_and_is_invertible(self):
        w = resample_zone.DepthWarp(20.0, 60.0, 30.0, 50.0)
        np.testing.assert_allclose(w.forward([20.0, 60.0, 10.0, 80.0]), [30.0, 50.0, 20.0, 70.0])
        np.testing.assert_allclose(w.inverse(w.forward([5.0, 40.0, 90.0])), [5.0, 40.0, 90.0])

    def test_squeeze_and_stretch_keep_a_linear_curve_on_the_new_depth(self):
        for tgt_top, tgt_base in [(30.0, 50.0), (30.0, 90.0)]:
            out = resample_zone.warp_log(self._grid(), resample_zone.DepthWarp(20.0, 60.0, tgt_top, tgt_base))
            inside = out[(out.tvd_msl > tgt_top + 1) & (out.tvd_msl < tgt_base - 1)]
            np.testing.assert_allclose(inside.GR_N, inside.tvd_msl_orig, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
