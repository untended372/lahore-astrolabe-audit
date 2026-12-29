"""Automated unit tests verifying all astronomical & geometric invariants."""
import math
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from astronomy_core import (
    angular_separation_deg,
    city_plate_geometry,
    dec_to_r_norm,
    ecl_to_eq,
    eq_to_ecl,
    iau2006_fw_matrix,
    lieske_1977_matrix,
    obliquity_deg,
    precess_stars,
    r_norm_to_dec,
    apply_proper_motion,
)
from measure_pointers import apply_homography, fit_ellipse_fitzgibbon, rectify_point, solve_homography_dlt
from multi_epoch_audit import sweep_epochs


class TestAstrolabeEngine(unittest.TestCase):
    def setUp(self):
        self.ref = pd.read_csv(ROOT / "data/reference_stars_j2000.csv")
        self.ra0 = self.ref["ra_j2000_deg"].values
        self.dec0 = self.ref["dec_j2000_deg"].values

    def test_matrix_orthogonality_and_det(self):
        for yr in [1437, 1567, 1653, 1701, 1950, 2000, 2026]:
            for fn in (lieske_1977_matrix, iau2006_fw_matrix):
                P = fn(yr)
                self.assertLess(np.max(np.abs(P.T @ P - np.eye(3))), 1e-13)
                self.assertAlmostEqual(np.linalg.det(P), 1.0, places=13)

    def test_iau2006_vs_lieske_parity(self):
        for yr, tol_arcsec in [(1437, 2.0), (1653, 1.5), (1950, 0.3), (2026, 0.2)]:
            r1, d1 = precess_stars(self.ra0, self.dec0, yr, "iau2006")
            r2, d2 = precess_stars(self.ra0, self.dec0, yr, "lieske1977")
            self.assertLess(float(np.max(angular_separation_deg(r1, d1, r2, d2) * 3600.0)), tol_arcsec)

    def test_ecliptic_round_trip(self):
        eps = obliquity_deg(1653.0)
        lon, lat = eq_to_ecl(self.ra0, self.dec0, eps)
        r_back, d_back = ecl_to_eq(lon, lat, eps)
        self.assertLess(float(np.max(angular_separation_deg(r_back, d_back, self.ra0, self.dec0))), 1e-11)

    def test_stereographic_round_trip(self):
        eps = obliquity_deg(1653.0)
        rn = dec_to_r_norm(self.dec0, eps)
        dec_back = r_norm_to_dec(rn, eps)
        self.assertLess(float(np.max(np.abs(dec_back - self.dec0))), 1e-12)

    def test_proper_motion_direction_and_magnitude(self):
        # Test 500-yr shift for synthetic star at RA=180, Dec=0, pmRA*=-1000, pmDec=-2000 mas/yr
        r1, d1 = apply_proper_motion([180.0], [0.0], [-1000.0], [-2000.0], 1500.0, 2000.0)
        sep_arcmin = float(angular_separation_deg([180.0], [0.0], r1, d1)[0] * 60.0)
        expected = math.hypot(1000.0, 2000.0) * 500.0 / 1000.0 / 60.0
        self.assertAlmostEqual(sep_arcmin, expected, places=2)

    def test_city_plate_horizon_lahore(self):
        g = city_plate_geometry(31.5497, obliquity_deg(1653.0), 263.0)
        self.assertAlmostEqual(g["horizon_center_y_south_mm"], 280.92, places=2)
        self.assertAlmostEqual(g["horizon_radius_mm"], 329.64, places=2)
        self.assertAlmostEqual(g["summer_solstice_noon_alt_deg"], 81.93, places=2)

    def test_fitzgibbon_ellipse_and_homography(self):
        a, tilt = 850.0, 14.0
        b = a * math.cos(math.radians(tilt))
        ang = math.radians(31.0)
        ts = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        px = 980.0 + a * np.cos(ts) * math.cos(ang) - b * np.sin(ts) * math.sin(ang)
        py = 1210.0 + a * np.cos(ts) * math.sin(ang) + b * np.sin(ts) * math.cos(ang)
        cx, cy, ae, be, ange = fit_ellipse_fitzgibbon(np.column_stack([px, py]))
        self.assertAlmostEqual(math.degrees(math.acos(be / ae)), tilt, places=4)
        self.assertLess(max(abs(rectify_point(px[i], py[i], cx, cy, ae, be, ange)[0] - 1.0) for i in range(16)), 1e-9)

        dst = np.array([[0, 1], [1, 0], [0, -1], [-1, 0]], dtype=float)
        H_true = np.array([[800.0, 35.0, 1000.0], [-25.0, 790.0, 1200.0], [1.2e-4, -1.5e-4, 1.0]])
        src = np.array([apply_homography(H_true, u, v) for u, v in dst])
        H_rec = solve_homography_dlt(src, dst)
        tx, ty = apply_homography(H_true, 0.3, -0.5)
        ru, rv = apply_homography(H_rec, tx, ty)
        self.assertLess(math.hypot(ru - 0.3, rv + 0.5), 1e-10)

    def test_epoch_separation_1437_vs_1653_vs_1701(self):
        rng = np.random.default_rng(7)
        for true_ep in (1437.0, 1653.0, 1701.0):
            eps = obliquity_deg(true_ep)
            ra_e, dec_e = precess_stars(self.ra0, self.dec0, true_ep, "iau2006")
            rt = dec_to_r_norm(dec_e, eps)
            x = rt * np.cos(np.radians(ra_e - 29.0)) + rng.normal(0, 1.5 / 900.0, len(self.ra0))
            y = rt * np.sin(np.radians(ra_e - 29.0)) + rng.normal(0, 1.5 / 900.0, len(self.ra0))
            _, _, _, _, byr, _, _, _ = sweep_epochs(np.hypot(x, y), np.degrees(np.arctan2(y, x)) % 360.0, self.ra0, self.dec0)
            self.assertLessEqual(abs(byr - true_ep), 25.0)


    def test_plate_250_5mm_and_azimuth_circle_sign(self):
        eps = obliquity_deg(1653.0)
        g250 = city_plate_geometry(31.5497, eps, 250.5)
        self.assertAlmostEqual(g250["horizon_center_y_south_mm"], 267.57, places=2)
        self.assertAlmostEqual(g250["horizon_radius_mm"], 313.98, places=2)

        k = 250.5 / math.tan(math.radians((90.0 + eps) / 2.0))
        phi = math.radians(31.5497)
        y_z = k * math.tan((math.pi / 2.0 - phi) / 2.0)
        yc = -k * math.tan(phi)
        for az_deg in (30.0, 60.0, 120.0, 150.0, 210.0, 240.0, 300.0, 330.0):
            A = math.radians(az_deg)
            xc = +k / (math.cos(phi) * math.tan(A))
            R_az = math.hypot(xc, y_z - yc)
            for alt_deg in (0.0, 20.0, 45.0, 75.0):
                a = math.radians(alt_deg)
                sin_d = math.sin(phi) * math.sin(a) + math.cos(phi) * math.cos(a) * math.cos(A)
                d = math.asin(max(-1.0, min(1.0, sin_d)))
                sin_H = -math.cos(a) * math.sin(A) / math.cos(d)
                cos_H = (math.sin(a) - math.sin(phi) * sin_d) / (math.cos(phi) * math.cos(d))
                r = k * math.tan((math.pi / 2.0 - d) / 2.0)
                self.assertLess(abs(math.hypot(r * sin_H - xc, r * cos_H - yc) - R_az), 1e-10)

        ep_df = pd.read_csv(ROOT / "data/epoch_summary_1437_2026.csv")
        hm_df = pd.read_csv(ROOT / "data/historical_workshop_models_1653.csv")
        self.assertIn(1555, set(ep_df["epoch_ce"].values))
        self.assertTrue(any("1555" in s for s in hm_df["workshop_hypothesis"].values))


if __name__ == "__main__":
    unittest.main(verbosity=2)
