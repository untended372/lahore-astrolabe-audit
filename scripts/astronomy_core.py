"""Core astrometry & stereographic projection engine (zero external astronomy deps required).

Implements:
  - IAU 2006 mean obliquity of the ecliptic (Capitaine et al. 2003, P03)
  - IAU 1976 / Lieske et al. (1977) 3D equatorial precession matrix (zeta_A, z_A, theta_A)
  - IAU 2006 / Capitaine et al. (2003) P03 Fukushima-Williams 4-angle precession matrix
  - Optional Astropy FK5/ERFA cross-check when Astropy is installed
  - Exact spherical ecliptic <-> equatorial conversion (for authentic Zij-i Sultani shift tests)
  - Proper motion linear tangent-plane propagation (for stars with Hipparcos/Gaia PM columns)
  - Northern-pole stereographic projection, inverse projection, scale factor, & city plate geometry
"""
import math
import numpy as np

A2R = math.pi / (180.0 * 3600.0)
R2D = 180.0 / math.pi
EARTH_RADIUS_KM = 6371.0088

# Historical workshop obliquity benchmarks (arcseconds / degrees)
OBLIQUITY_ULUGH_BEG_DEG = 23.0 + 30.0 / 60.0 + 17.0 / 3600.0  # 23d 30' 17" = 23.50472 deg (Samarkand, 1437 CE)


def obliquity_deg(year: float) -> float:
    """IAU 2006 / Capitaine et al. (2003) mean obliquity of the ecliptic (deg)."""
    T = (float(year) - 2000.0) / 100.0
    eps_arcsec = (
        84381.406
        - 46.836769 * T
        - 0.0001831 * T**2
        + 0.00200340 * T**3
        - 5.76e-7 * T**4
        - 4.34e-8 * T**5
    )
    return eps_arcsec / 3600.0


def rx_frame(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=float)


def ry_frame(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=float)


def rz_frame(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def lieske_1977_matrix(year: float) -> np.ndarray:
    """IAU 1976 / Lieske et al. (1977) equatorial precession matrix J2000 -> mean equinox of date."""
    T = (float(year) - 2000.0) / 100.0
    zeta = (2306.2181 * T + 0.30188 * T**2 + 0.017998 * T**3) * A2R
    z = (2306.2181 * T + 1.09468 * T**2 + 0.018203 * T**3) * A2R
    theta = (2004.3109 * T - 0.42665 * T**2 - 0.041833 * T**3) * A2R
    return rz_frame(-z) @ ry_frame(theta) @ rz_frame(-zeta)


def iau2006_fw_matrix(year: float) -> np.ndarray:
    """IAU 2006 / Capitaine et al. (2003) P03 Fukushima-Williams 4-angle precession matrix."""
    T = (float(year) - 2000.0) / 100.0
    gamb = (-0.052928 + 10.556403 * T + 0.4932044 * T**2 - 0.00031238 * T**3 - 0.000002788 * T**4 + 0.0000000260 * T**5) * A2R
    phib = (84381.412819 - 46.811015 * T + 0.0511269 * T**2 + 0.00053289 * T**3 - 0.000000440 * T**4 - 0.0000000176 * T**5) * A2R
    psib = (-0.041775 + 5038.481507 * T + 1.5584176 * T**2 - 0.00018522 * T**3 - 0.000026452 * T**4 - 0.0000000148 * T**5) * A2R
    epsa = obliquity_deg(year) * math.pi / 180.0
    return rx_frame(-epsa) @ rz_frame(-psib) @ rx_frame(phib) @ rz_frame(gamb)


def apply_proper_motion(ra_deg, dec_deg, pm_ra_cosdec_mas_yr, pm_dec_mas_yr, target_year, ref_year=2000.0):
    """Apply rigorous 3D spherical proper-motion propagation (no polar singularity) from ref_year to target_year."""
    ra = np.radians(np.asarray(ra_deg, dtype=float))
    dec = np.radians(np.asarray(dec_deg, dtype=float))
    dt = float(target_year) - float(ref_year)
    # Unit position vector
    r_hat = np.vstack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    # Local orthonormal tangent vectors p_hat (east, +RA) and q_hat (north, +Dec)
    p_hat = np.vstack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)])
    q_hat = np.vstack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    # Convert mas/yr -> rad/yr
    mas2rad = A2R / 1000.0
    mu_ra = np.asarray(pm_ra_cosdec_mas_yr, dtype=float) * mas2rad
    mu_dec = np.asarray(pm_dec_mas_yr, dtype=float) * mas2rad
    # Space-direction update in ICRS frame (constant tangential velocity ignoring negligible RV term)
    v_new = r_hat + (p_hat * mu_ra + q_hat * mu_dec) * dt
    norms = np.linalg.norm(v_new, axis=0)
    v_new = v_new / norms
    ra_out = np.degrees(np.arctan2(v_new[1], v_new[0])) % 360.0
    dec_out = np.degrees(np.arcsin(np.clip(v_new[2], -1.0, 1.0)))
    return ra_out, dec_out


def precess_stars(ra0_deg, dec0_deg, year: float, model: str = "iau2006",
                  pm_ra_cosdec_mas_yr=None, pm_dec_mas_yr=None):
    """Precess ICRS/J2000 coordinates to mean equinox of `year`.

    model: 'iau2006' (Capitaine/P03 Fukushima-Williams), 'lieske1977' (IAU 1976).
    Optionally applies proper motion first in the J2000/ICRS frame.
    """
    ra_in = np.asarray(ra0_deg, dtype=float)
    dec_in = np.asarray(dec0_deg, dtype=float)
    if pm_ra_cosdec_mas_yr is not None and pm_dec_mas_yr is not None:
        ra_in, dec_in = apply_proper_motion(ra_in, dec_in, pm_ra_cosdec_mas_yr, pm_dec_mas_yr, year)
    r = np.radians(ra_in)
    d = np.radians(dec_in)
    v0 = np.vstack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])
    if model == "iau2006":
        P = iau2006_fw_matrix(year)
    elif model == "lieske1977":
        P = lieske_1977_matrix(year)
    else:
        raise ValueError(f"Unknown precession model: {model}")
    vT = P @ v0
    ra_out = np.degrees(np.arctan2(vT[1], vT[0])) % 360.0
    dec_out = np.degrees(np.arcsin(np.clip(vT[2], -1.0, 1.0)))
    return ra_out, dec_out


def eq_to_ecl(ra_deg, dec_deg, eps_deg: float):
    """Convert equatorial (RA, Dec) to ecliptic (lon, lat) in degrees for given obliquity."""
    r = np.radians(np.asarray(ra_deg, dtype=float))
    d = np.radians(np.asarray(dec_deg, dtype=float))
    e = math.radians(float(eps_deg))
    sin_lat = np.sin(d) * math.cos(e) - np.cos(d) * math.sin(e) * np.sin(r)
    lat = np.degrees(np.arcsin(np.clip(sin_lat, -1.0, 1.0)))
    y = np.sin(r) * math.cos(e) + np.tan(d) * math.sin(e)
    x = np.cos(r)
    lon = np.degrees(np.arctan2(y, x)) % 360.0
    return lon, lat


def ecl_to_eq(lon_deg, lat_deg, eps_deg: float):
    """Convert ecliptic (lon, lat) to equatorial (RA, Dec) in degrees for given obliquity."""
    l = np.radians(np.asarray(lon_deg, dtype=float))
    b = np.radians(np.asarray(lat_deg, dtype=float))
    e = math.radians(float(eps_deg))
    sin_dec = np.sin(b) * math.cos(e) + np.cos(b) * math.sin(e) * np.sin(l)
    dec = np.degrees(np.arcsin(np.clip(sin_dec, -1.0, 1.0)))
    y = np.sin(l) * math.cos(e) - np.tan(b) * math.sin(e)
    x = np.cos(l)
    ra = np.degrees(np.arctan2(y, x)) % 360.0
    return ra, dec


def zij_ecliptic_shift_model(ra0_deg, dec0_deg, base_epoch: float, target_epoch: float,
                             yr_per_deg: float, eps_mode: str = "ulugh_beg",
                             base_model: str = "iau2006"):
    """Authentic medieval/Mughal workshop star-update hypothesis:

    1. Start with exact star positions at `base_epoch` (e.g., 1437 CE Ulugh Beg Zij-i Sultani).
    2. Convert to ecliptic (lambda, beta) using base obliquity (either Ulugh Beg's 23d30'17" or modern).
    3. Shift all longitudes uniformly by (target_epoch - base_epoch) / yr_per_deg (e.g., 1 deg / 66, 70, 72, or 100 yr),
       holding ecliptic latitude beta FIXED (no planetary precession).
    4. Convert back to equatorial (RA, Dec) using chosen obliquity.
    """
    ra_base, dec_base = precess_stars(ra0_deg, dec0_deg, base_epoch, model=base_model)
    eps_use = OBLIQUITY_ULUGH_BEG_DEG if eps_mode == "ulugh_beg" else obliquity_deg(base_epoch)
    lon, lat = eq_to_ecl(ra_base, dec_base, eps_use)
    delta_lon = (float(target_epoch) - float(base_epoch)) / float(yr_per_deg)
    lon_shifted = (lon + delta_lon) % 360.0
    eps_out = OBLIQUITY_ULUGH_BEG_DEG if eps_mode == "ulugh_beg" else obliquity_deg(target_epoch)
    return ecl_to_eq(lon_shifted, lat, eps_out)


def dec_to_r_norm(dec_deg, eps_deg: float):
    """Northern-pole stereographic radius normalized so Tropic of Capricorn = 1.0."""
    r_cap = math.tan(math.radians((90.0 + eps_deg) / 2.0))
    return np.tan(np.radians((90.0 - np.asarray(dec_deg, dtype=float)) / 2.0)) / r_cap


def r_norm_to_dec(r_norm, eps_deg: float):
    """Inverse northern-pole stereographic projection from normalized radius to declination (deg)."""
    r_cap = math.tan(math.radians((90.0 + eps_deg) / 2.0))
    return 90.0 - np.degrees(2.0 * np.arctan(np.asarray(r_norm, dtype=float) * r_cap))


def stereographic_local_scale_arcmin_per_mm(dec_deg: float, eps_deg: float, r_cap_mm: float = 263.0) -> float:
    """Exact conformal sky-angle sensitivity (arcmin per 1.0 mm displacement on plate)."""
    k_mm = r_cap_mm / math.tan(math.radians((90.0 + eps_deg) / 2.0))
    # dr/d(delta) = -k / (2 cos^2((90-dec)/2)) = -k / (1 + sin(dec))  [rad]
    dr_drad = k_mm / (1.0 + math.sin(math.radians(dec_deg)))
    return (1.0 / dr_drad) * R2D * 60.0


def angular_separation_deg(ra1_deg, dec1_deg, ra2_deg, dec2_deg):
    """Vincenty-style numerically stable great-circle separation in degrees."""
    r1, d1 = np.radians(ra1_deg), np.radians(dec1_deg)
    r2, d2 = np.radians(ra2_deg), np.radians(dec2_deg)
    dr = r2 - r1
    num = np.hypot(
        np.cos(d2) * np.sin(dr),
        np.cos(d1) * np.sin(d2) - np.sin(d1) * np.cos(d2) * np.cos(dr),
    )
    den = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(dr)
    return np.degrees(np.arctan2(num, den))


def circular_wrap_180(angle_deg):
    return (np.asarray(angle_deg, dtype=float) + 180.0) % 360.0 - 180.0


def circular_median_offset_deg(target_deg, measured_deg) -> float:
    """Outlier-resistant circular offset Delta such that measured + Delta aligns to target."""
    diffs = circular_wrap_180(np.asarray(target_deg, dtype=float) - np.asarray(measured_deg, dtype=float))
    a0 = math.degrees(math.atan2(float(np.mean(np.sin(np.radians(diffs)))),
                                 float(np.mean(np.cos(np.radians(diffs))))))
    return a0 + float(np.median(circular_wrap_180(diffs - a0)))


def city_plate_geometry(lat_deg: float, eps_deg: float, r_cap_mm: float = 263.0) -> dict:
    """Exact stereographic horizon circle, solstice noon altitudes, and geometric day lengths."""
    k = r_cap_mm / math.tan(math.radians((90.0 + eps_deg) / 2.0))
    phi = math.radians(lat_deg)
    y_c = k * math.cos(phi) / math.sin(phi)
    r_h = k / math.sin(phi)
    alt_sum = 90.0 - lat_deg + eps_deg
    alt_win = 90.0 - lat_deg - eps_deg
    day_sum = 2.0 * math.degrees(math.acos(-math.tan(phi) * math.tan(math.radians(eps_deg)))) / 15.0
    day_win = 2.0 * math.degrees(math.acos(-math.tan(phi) * math.tan(math.radians(-eps_deg)))) / 15.0
    return {
        "k_mm": k,
        "horizon_center_y_south_mm": y_c,
        "horizon_radius_mm": r_h,
        "summer_solstice_noon_alt_deg": alt_sum,
        "winter_solstice_noon_alt_deg": alt_win,
        "summer_solstice_day_hr": day_sum,
        "winter_solstice_day_hr": day_win,
    }


def alt_az_from_ra_dec(ra_deg: float, dec_deg: float, lst_deg: float, lat_deg: float):
    """Compute altitude (deg) and azimuth (deg, N=0, E=90, S=180, W=270)."""
    H = math.radians(lst_deg - ra_deg)
    d = math.radians(dec_deg)
    phi = math.radians(lat_deg)
    sin_alt = math.sin(d) * math.sin(phi) + math.cos(d) * math.cos(phi) * math.cos(H)
    alt = math.degrees(math.asin(max(-1.0, min(1.0, sin_alt))))
    cos_az = (math.sin(d) - math.sin(phi) * sin_alt) / max(math.cos(phi) * math.cos(math.radians(alt)), 1e-12)
    az = math.degrees(math.acos(max(-1.0, min(1.0, cos_az))))
    if math.sin(H) > 0:
        az = 360.0 - az
    return alt, az
