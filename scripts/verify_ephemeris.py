"""Generate all pre-registered verified CSV tables for Khalili SCI 53 (v0.4)."""
from pathlib import Path
import numpy as np
import pandas as pd

from astronomy_core import (
    OBLIQUITY_ULUGH_BEG_DEG,
    angular_separation_deg,
    circular_median_offset_deg,
    city_plate_geometry,
    dec_to_r_norm,
    obliquity_deg,
    precess_stars,
    stereographic_local_scale_arcmin_per_mm,
    zij_ecliptic_shift_model,
)

EPOCHS = [
    (1400, "Historical century"),
    (1437, "Ulugh Beg Zij-i Sultani (Samarkand)"),
    (1500, "Historical century"),
    (1555, "King (2000) counter-attribution (~1550s, Maqsud Hirawi)"),
    (1567, "Earliest dated Lahore astrolabe (Allah-Dad, 975 AH)"),
    (1600, "Historical century"),
    (1634, "Qaim Muhammad (Oxford Inv. 42730)"),
    (1637, "Muhammad Muqim peak production"),
    (1648, "Sarma (2017/2019) SCI 53 build window start"),
    (1653, "SCI 53 Sarma mid-epoch baseline"),
    (1658, "SCI 53 window end / Oxford Inv. 53637"),
    (1701, "Sanskrit/Hindi inscriptions added to SCI 53"),
    (1750, "Historical half-century"),
    (1800, "Historical century"),
    (1850, "Historical half-century"),
    (1900, "Modern decade"),
    (1910, "Modern decade"),
    (1920, "Modern decade"),
    (1930, "Modern decade"),
    (1940, "Modern decade"),
    (1950, "B1950.0 classical catalog"),
    (1960, "Modern decade"),
    (1970, "Modern decade"),
    (1980, "Modern decade"),
    (1990, "Modern decade"),
    (2000, "J2000.0 ICRS reference"),
    (2010, "Modern decade"),
    (2020, "Modern decade"),
    (2026, "Current sky (Dec 2026)"),
]


def main():
    data_dir = Path("data")
    ref = pd.read_csv(data_dir / "reference_stars_j2000.csv")
    ra0, dec0 = ref["ra_j2000_deg"].values, ref["dec_j2000_deg"].values
    ra1653, dec1653 = precess_stars(ra0, dec0, 1653.0, "iau2006")
    eps1653 = obliquity_deg(1653.0)

    eph_rows, sum_rows = [], []
    for yr, note in EPOCHS:
        eps = obliquity_deg(yr)
        ra_p, dec_p = precess_stars(ra0, dec0, yr, "iau2006")
        ra_l, dec_l = precess_stars(ra0, dec0, yr, "lieske1977")
        parity_arcsec = angular_separation_deg(ra_p, dec_p, ra_l, dec_l) * 3600.0
        sep_1653 = angular_separation_deg(ra_p, dec_p, ra1653, dec1653)
        sep_2000 = angular_separation_deg(ra_p, dec_p, ra0, dec0)
        rn = dec_to_r_norm(dec_p, eps)
        for i, row in ref.iterrows():
            eph_rows.append({
                "epoch_ce": yr, "star_name": row["star_name"], "bayer": row["bayer_designation"],
                "obliquity_deg": round(eps, 5), "ra_deg": round(float(ra_p[i]), 5), "dec_deg": round(float(dec_p[i]), 5),
                "r_norm_capricorn": round(float(rn[i]), 6),
                "r_mm_plate_250_5mm": round(float(rn[i] * 250.5), 2),
                "r_mm_outer_263mm": round(float(rn[i] * 263.0), 2),
                "sep_vs_1653_deg": round(float(sep_1653[i]), 4),
                "sep_vs_j2000_deg": round(float(sep_2000[i]), 4),
                "iau2006_vs_lieske_arcsec": round(float(parity_arcsec[i]), 3),
            })
        sum_rows.append({
            "epoch_ce": yr, "obliquity_deg": round(eps, 5),
            "mean_sep_vs_1653_deg": round(float(np.mean(sep_1653)), 4),
            "max_sep_vs_1653_deg": round(float(np.max(sep_1653)), 4),
            "mean_sep_vs_j2000_deg": round(float(np.mean(sep_2000)), 4),
            "max_iau2006_vs_lieske_arcsec": round(float(np.max(parity_arcsec)), 3),
            "note": note,
        })

    pd.DataFrame(eph_rows).to_csv(data_dir / "precession_ephemeris_1437_2026.csv", index=False)
    pd.DataFrame(sum_rows).to_csv(data_dir / "epoch_summary_1437_2026.csv", index=False)

    city_rows = []
    for city, lat, lon in [("Lahore", 31.5497, 74.3436), ("Delhi", 28.6139, 77.2090), ("Agra", 27.1767, 78.0081)]:
        g263 = city_plate_geometry(lat, eps1653, 263.0)
        g250 = city_plate_geometry(lat, eps1653, 250.5)
        g225 = city_plate_geometry(lat, eps1653, 225.0)
        city_rows.append({
            "city": city, "lat_deg_n": lat, "lon_deg_e": lon, "epoch_ce": 1653,
            "obliquity_deg": round(eps1653, 5),
            "r_cap_outer_mm": 263.0,
            "horizon_center_y_263mm": round(g263["horizon_center_y_south_mm"], 2),
            "horizon_radius_263mm": round(g263["horizon_radius_mm"], 2),
            "r_cap_plate_mm": 250.5,
            "horizon_center_y_250_5mm": round(g250["horizon_center_y_south_mm"], 2),
            "horizon_radius_250_5mm": round(g250["horizon_radius_mm"], 2),
            "horizon_center_y_225mm": round(g225["horizon_center_y_south_mm"], 2),
            "horizon_radius_225mm": round(g225["horizon_radius_mm"], 2),
            "summer_solstice_noon_alt_deg": round(g250["summer_solstice_noon_alt_deg"], 2),
            "winter_solstice_noon_alt_deg": round(g250["winter_solstice_noon_alt_deg"], 2),
            "summer_solstice_day_hr": round(g250["summer_solstice_day_hr"], 2),
            "winter_solstice_day_hr": round(g250["winter_solstice_day_hr"], 2),
        })
    pd.DataFrame(city_rows).to_csv(data_dir / "city_plates_sci53.csv", index=False)

    ra1437, dec1437 = precess_stars(ra0, dec0, 1437.0, "iau2006")
    ra1555, dec1555 = precess_stars(ra0, dec0, 1555.0, "iau2006")
    ra1701, dec1701 = precess_stars(ra0, dec0, 1701.0, "iau2006")
    ra2026, dec2026 = precess_stars(ra0, dec0, 2026.0, "iau2006")
    sens_rows = []
    for i, row in ref.iterrows():
        rn_i = float(dec_to_r_norm(dec1653[i], eps1653))
        sens_rows.append({
            "star_name": row["star_name"], "ra_1653_deg": round(float(ra1653[i]), 3),
            "dec_1653_deg": round(float(dec1653[i]), 3), "r_norm_1653": round(rn_i, 5),
            "on_standard_plate": bool(rn_i <= 1.0),
            "r_mm_at_250_5": round(rn_i * 250.5, 2), "r_mm_at_263": round(rn_i * 263.0, 2),
            "arcmin_per_mm_263": round(stereographic_local_scale_arcmin_per_mm(float(dec1653[i]), eps1653, 263.0), 2),
            "arcmin_per_mm_250_5": round(stereographic_local_scale_arcmin_per_mm(float(dec1653[i]), eps1653, 250.5), 2),
            "arcmin_per_mm_225": round(stereographic_local_scale_arcmin_per_mm(float(dec1653[i]), eps1653, 225.0), 2),
            "shift_1437_1653_deg": round(float(angular_separation_deg(ra1437[i], dec1437[i], ra1653[i], dec1653[i])), 3),
            "shift_1555_1653_deg": round(float(angular_separation_deg(ra1555[i], dec1555[i], ra1653[i], dec1653[i])), 3),
            "shift_1653_1701_arcmin": round(float(angular_separation_deg(ra1653[i], dec1653[i], ra1701[i], dec1701[i]) * 60.0), 1),
            "shift_1653_2026_deg": round(float(angular_separation_deg(ra1653[i], dec1653[i], ra2026[i], dec2026[i])), 3),
        })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(data_dir / "error_sensitivity_budget.csv", index=False)

    on_plate = ~ref["star_name"].isin(["Antares", "Fomalhaut"]).values
    on_scales_250 = sens_df.loc[on_plate, "arcmin_per_mm_250_5"].values
    s_min_250, s_max_250 = float(np.min(on_scales_250)), float(np.max(on_scales_250))
    s_med_250 = float(np.median(on_scales_250))

    hm_rows = []
    def _compare(label, ra_h, dec_h, dlam_desc, eps_used):
        raw_sep = angular_separation_deg(ra_h[on_plate], dec_h[on_plate], ra1653[on_plate], dec1653[on_plate])
        off = circular_median_offset_deg(ra1653[on_plate], ra_h[on_plate])
        rot_sep = angular_separation_deg((ra_h[on_plate] + off) % 360.0, dec_h[on_plate], ra1653[on_plate], dec1653[on_plate])
        rms_am = float(np.sqrt(np.mean(rot_sep**2)) * 60.0)
        hm_rows.append({
            "workshop_hypothesis": label, "applied_shift_rule": dlam_desc,
            "obliquity_used_deg": round(eps_used, 4),
            "raw_median_err_deg": round(float(np.median(raw_sep)), 4),
            "raw_max_err_deg": round(float(np.max(raw_sep)), 4),
            "rete_rot_inv_rms_arcmin": round(rms_am, 2),
            "rete_rot_inv_max_arcmin": round(float(np.max(rot_sep) * 60.0), 2),
            "mm_rms_min_capella_250_5": round(rms_am / s_max_250, 3),
            "mm_rms_med_plate_250_5": round(rms_am / s_med_250, 3),
            "mm_rms_max_sirius_250_5": round(rms_am / s_min_250, 3),
        })

    _compare("Unmodified 1437 CE Ulugh Beg Zij", ra1437, dec1437, "Δλ = 0° (no update)", obliquity_deg(1437.0))
    _compare("King (2000) ~1555 CE (Maqsud Hirawi)", ra1555, dec1555, "True sky −98 yr", obliquity_deg(1555.0))
    for rate, name in [(100.0, "Ptolemy 1°/100 yr"), (71.6, "Exact mean 1°/71.6 yr"),
                       (70.0, "Tusi / Ulugh Beg 1°/70 yr"), (66.0, "al-Battani / al-Sufi 1°/66 yr")]:
        rz, dz = zij_ecliptic_shift_model(ra0, dec0, 1437.0, 1653.0, rate, eps_mode="ulugh_beg")
        _compare(f"1437 Zij + {name}", rz, dz, f"Δλ = +{216.0/rate:.2f}° (β fixed)", OBLIQUITY_ULUGH_BEG_DEG)
    _compare("1701 CE Sanskrit rework epoch", ra1701, dec1701, "True sky +48 yr", obliquity_deg(1701.0))
    pd.DataFrame(hm_rows).to_csv(data_dir / "historical_workshop_models_1653.csv", index=False)
    print("Generated all 5 verified v0.4 tables.")


if __name__ == "__main__":
    main()
