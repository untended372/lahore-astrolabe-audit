"""Audit engraved historical city coordinates (e.g., Oxford Inv. 53637's 92 cities).

Compares engraved latitude/longitude against modern GPS coordinates, optionally
fitting the constant prime-meridian offset (since Mughal/Islamic tables often
measured longitude east of the Fortunate Isles / Canary Islands instead of Greenwich).

Usage:
  python scripts/city_gazetteer_audit.py --cities data/cities_gazetteer_HSM53637.csv --fit-meridian --out results/HSM_53637_city_errors.csv
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def circular_wrap_180(deg):
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def main():
    parser = argparse.ArgumentParser(description="Grade engraved astrolabe city coordinates vs. modern GPS.")
    parser.add_argument("--cities", required=True, help="CSV matching cities_gazetteer_template.csv")
    parser.add_argument("--fit-meridian", action="store_true", help="Subtract median prime-meridian longitude shift")
    parser.add_argument("--out", default="results/city_errors.csv", help="Output CSV path")
    args = parser.parse_args()

    df = pd.read_csv(args.cities).dropna(subset=["engraved_lat_deg", "engraved_lon_deg", "modern_lat_deg", "modern_lon_deg"]).copy()
    if df.empty:
        raise ValueError("No complete city rows found in CSV.")

    df["err_lat_deg"] = np.round(df["engraved_lat_deg"] - df["modern_lat_deg"], 3)
    raw_lon_diff = circular_wrap_180(df["engraved_lon_deg"] - df["modern_lon_deg"])

    if args.fit_meridian:
        meridian_shift = float(np.median(raw_lon_diff))
        print(f"Fitted prime-meridian shift (engraved - Greenwich): {meridian_shift:+.3f} deg")
    else:
        meridian_shift = 0.0

    adjusted_lon = df["engraved_lon_deg"] - meridian_shift
    df["err_lon_adj_deg"] = np.round(circular_wrap_180(adjusted_lon - df["modern_lon_deg"]), 3)
    df["great_circle_err_km"] = np.round(
        haversine_km(df["engraved_lat_deg"], adjusted_lon, df["modern_lat_deg"], df["modern_lon_deg"]),
        1,
    )

    print(f"Cities audited       : {len(df)}")
    print(f"Median |lat| error   : {df['err_lat_deg'].abs().median():.2f} deg")
    print(f"Median |lon| error   : {df['err_lon_adj_deg'].abs().median():.2f} deg")
    print(f"Median distance err  : {df['great_circle_err_km'].median():.1f} km")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved city audit to {out_path}")


if __name__ == "__main__":
    main()
