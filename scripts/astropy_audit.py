"""Lahore Astrolabe Astronomical Accuracy Audit (Astropy + ERFA precession).

Projects J2000 reference stars to the instrument's historical epoch (e.g. J1653.0),
maps them onto a northern-pole stereographic astrolabe rete, aligns the image's
arbitrary rotation angle via circular median offset, and computes:
  - Radial declination residual (deg)
  - Right ascension residual after rotation alignment (deg)
  - True great-circle angular separation (deg and arcmin)

Usage:
  python scripts/astropy_audit.py --self-test
  python scripts/astropy_audit.py --measurements data/star_measurements_SCI53.csv --epoch 1653 --out-dir results/
"""
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from astropy.coordinates import FK5, SkyCoord
    from astropy.time import Time
    import astropy.units as u
    HAS_ASTROPY = True
except ImportError:
    HAS_ASTROPY = False


def obliquity_deg(year):
    """Laskar / IAU mean obliquity of the ecliptic (arcsec polynomial), valid across millennia."""
    T = (year - 2000.0) / 100.0
    eps_arcsec = (
        84381.406
        - 46.836769 * T
        - 0.0001831 * T**2
        + 0.00200340 * T**3
        - 5.76e-7 * T**4
        - 4.34e-8 * T**5
    )
    return eps_arcsec / 3600.0


def dec_to_r_norm(dec_deg, eps_deg):
    """Northern-pole stereographic radius normalized to Tropic of Capricorn (r_cap = 1.0)."""
    r_cap = math.tan(math.radians((90.0 + eps_deg) / 2.0))
    return np.tan(np.radians((90.0 - np.asarray(dec_deg, dtype=float)) / 2.0)) / r_cap


def r_norm_to_dec(r_norm, eps_deg):
    """Inverse stereographic projection from normalized radius to declination (deg)."""
    r_cap = math.tan(math.radians((90.0 + eps_deg) / 2.0))
    colat_rad = 2.0 * np.arctan(np.asarray(r_norm, dtype=float) * r_cap)
    return 90.0 - np.degrees(colat_rad)


def angular_separation_deg(ra1_deg, dec1_deg, ra2_deg, dec2_deg):
    """Spherical law / Vincenty-style stable great-circle separation in degrees."""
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
    return (np.asarray(angle_deg) + 180.0) % 360.0 - 180.0


def precess_stars_to_epoch(ref_df, epoch_year):
    """Precess J2000 reference stars to mean equinox of epoch_year."""
    if HAS_ASTROPY:
        sc = SkyCoord(
            ra=ref_df["ra_j2000_deg"].values * u.deg,
            dec=ref_df["dec_j2000_deg"].values * u.deg,
            frame="icrs",
        )
        sc_ep = sc.transform_to(FK5(equinox=Time(epoch_year, format="jyear")))
        return sc_ep.ra.deg, sc_ep.dec.deg
    else:
        raise RuntimeError(
            "Astropy is required for historical FK5/ERFA precession. "
            "Install with: pip install astropy"
        )


def run_audit(meas_df, ref_df, epoch_year, instrument_id="AST", out_dir=None, check_mirror=True):
    eps = obliquity_deg(epoch_year)
    ref = ref_df.copy()
    ra_ep, dec_ep = precess_stars_to_epoch(ref, epoch_year)
    ref["ra_epoch_deg"] = ra_ep
    ref["dec_epoch_deg"] = dec_ep
    ref["r_true_norm"] = dec_to_r_norm(dec_ep, eps)

    merged = meas_df.merge(ref, on="star_name", how="inner")
    if merged.empty:
        raise ValueError("No matching star_name rows between measurements CSV and reference_stars_j2000.csv.")

    # Standard planispheric astrolabe viewed from front: RA increases counterclockwise
    # Check both orientations (+theta and -theta) to catch flipped photos automatically.
    best = None
    candidates = [1, -1] if check_mirror else [1]
    for sign in candidates:
        theta_signed = sign * merged["theta_img_deg"].values
        diffs = circular_wrap_180(merged["ra_epoch_deg"].values - theta_signed)
        # Circular mean initial guess, then median around it for outlier robustness
        ang0 = math.degrees(math.atan2(np.mean(np.sin(np.radians(diffs))), np.mean(np.cos(np.radians(diffs)))))
        delta_theta = ang0 + np.median(circular_wrap_180(diffs - ang0))
        ra_meas = (theta_signed + delta_theta) % 360.0
        dec_meas = r_norm_to_dec(merged["r_norm_capricorn"].values, eps)
        sep_deg = angular_separation_deg(ra_meas, dec_meas, merged["ra_epoch_deg"].values, merged["dec_epoch_deg"].values)
        med_err = float(np.median(sep_deg))
        if best is None or med_err < best["med_err"]:
            best = {
                "sign": sign,
                "delta_theta": delta_theta,
                "ra_meas": ra_meas,
                "dec_meas": dec_meas,
                "sep_deg": sep_deg,
                "med_err": med_err,
            }

    out = merged[[
        "star_name", "bayer_designation", "r_norm_capricorn", "theta_img_deg",
        "r_true_norm", "ra_epoch_deg", "dec_epoch_deg"
    ]].copy()
    out["ra_meas_deg"] = np.round(best["ra_meas"], 3)
    out["dec_meas_deg"] = np.round(best["dec_meas"], 3)
    out["err_ra_deg"] = np.round(circular_wrap_180(best["ra_meas"] - out["ra_epoch_deg"].values), 3)
    out["err_dec_deg"] = np.round(best["dec_meas"] - out["dec_epoch_deg"].values, 3)
    out["err_r_norm"] = np.round(out["r_norm_capricorn"] - out["r_true_norm"], 5)
    out["sep_deg"] = np.round(best["sep_deg"], 3)
    out["sep_arcmin"] = np.round(best["sep_deg"] * 60.0, 1)

    print(f"\n=== Accuracy Audit: {instrument_id} @ Epoch J{epoch_year:.1f} (obliquity {eps:.4f} deg) ===")
    print(f"Matched stars : {len(out)}")
    print(f"Orientation   : sign={best['sign']} | rotation offset={best['delta_theta']:.2f} deg")
    print(f"Median error  : {out['sep_deg'].median():.3f} deg ({out['sep_arcmin'].median():.1f} arcmin)")
    print(f"Mean error    : {out['sep_deg'].mean():.3f} deg | RMS error: {math.sqrt(np.mean(out['sep_deg']**2)):.3f} deg")
    print(f"Mean Dec bias : {out['err_dec_deg'].mean():+.3f} deg | Max star error: {out['sep_deg'].max():.3f} deg")
    print("\n" + out[["star_name", "ra_epoch_deg", "dec_epoch_deg", "ra_meas_deg", "dec_meas_deg", "err_ra_deg", "err_dec_deg", "sep_deg"]].to_string(index=False))

    if out_dir:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        csv_file = out_path / f"{instrument_id}_J{int(epoch_year)}_error_report.csv"
        out.to_csv(csv_file, index=False)

        # Polar diagnostic overlay plot
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection="polar")
        t_true = np.radians(out["ra_epoch_deg"].values)
        r_true = out["r_true_norm"].values
        t_meas = np.radians(out["ra_meas_deg"].values)
        r_meas = out["r_norm_capricorn"].values

        ax.scatter(t_true, r_true, s=65, facecolors="none", edgecolors="#1f77b4", linewidths=1.8, label=f"True sky J{int(epoch_year)}")
        ax.scatter(t_meas, r_meas, s=45, color="#d97706", label="Measured pointer tips")
        for i, row in out.iterrows():
            ax.plot([t_true[i], t_meas[i]], [r_true[i], r_meas[i]], color="#dc2626", linewidth=1.0, alpha=0.7)
            ax.text(t_true[i], r_true[i] + 0.04, row["star_name"], fontsize=7, ha="center")
        ax.set_rmax(1.08)
        ax.set_title(f"{instrument_id}: Engraved Star Pointers vs. True Sky J{int(epoch_year)}\n(Median sep = {out['sep_deg'].median():.2f} deg)", pad=18)
        ax.legend(loc="lower left", bbox_to_anchor=(-0.1, -0.1))
        plt.tight_layout()
        plot_file = out_path / f"{instrument_id}_J{int(epoch_year)}_overlay.png"
        fig.savefig(plot_file, dpi=180)
        plt.close(fig)
        print(f"\nSaved report: {csv_file}")
        print(f"Saved plot  : {plot_file}")

    return out


def run_self_test(ref_df):
    """Pure round-trip check verifying stereographic & alignment math = 0.000 deg error."""
    epoch_year = 1653.0
    eps = obliquity_deg(epoch_year)
    if HAS_ASTROPY:
        ra_ep, dec_ep = precess_stars_to_epoch(ref_df, epoch_year)
        mode = "Astropy FK5/ERFA"
    else:
        # Fallback pure-math check when Astropy isn't installed locally
        ra_ep = ref_df["ra_j2000_deg"].values.copy()
        dec_ep = ref_df["dec_j2000_deg"].values.copy()
        mode = "J2000 identity fallback (Astropy not installed in this Python env)"

    fake_rot = 37.5
    r_norm = dec_to_r_norm(dec_ep, eps)
    theta_img = (ra_ep - fake_rot) % 360.0
    dec_back = r_norm_to_dec(r_norm, eps)
    diffs = circular_wrap_180(ra_ep - theta_img)
    rec_ra = (theta_img + np.median(diffs)) % 360.0
    sep = angular_separation_deg(rec_ra, dec_back, ra_ep, dec_ep)
    print(f"[SELF-TEST] Mode: {mode}")
    print(f"[SELF-TEST] Obliquity @ 1653.0 CE = {eps:.5f} deg")
    print(f"[SELF-TEST] Max round-trip residual across {len(sep)} stars = {np.max(sep):.10f} deg")
    assert np.max(sep) < 1e-9, "Stereographic round-trip failed!"
    print("[SELF-TEST] PASSED — math engine is exact.")


def main():
    parser = argparse.ArgumentParser(description="Audit Lahore astrolabe star pointers against historical sky.")
    parser.add_argument("--ref", default="data/reference_stars_j2000.csv", help="Reference J2000 star catalog CSV")
    parser.add_argument("--measurements", help="Measured star pointer CSV from measure_pointers.py")
    parser.add_argument("--epoch", type=float, default=1653.0, help="Epoch CE of instrument (e.g., 1653 for SCI 53)")
    parser.add_argument("--instrument", default="SCI_53", help="Label for output reports")
    parser.add_argument("--out-dir", default="results", help="Directory to write CSV report & plot")
    parser.add_argument("--self-test", action="store_true", help="Run zero-residual math verification only")
    args = parser.parse_args()

    ref_df = pd.read_csv(args.ref)
    if args.self_test:
        run_self_test(ref_df)
        return

    if not args.measurements:
        raise ValueError("Provide --measurements path/to/file.csv (or run --self-test).")

    meas_df = pd.read_csv(args.measurements)
    meas_df = meas_df.dropna(subset=["r_norm_capricorn", "theta_img_deg"])
    run_audit(meas_df, ref_df, args.epoch, instrument_id=args.instrument, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
