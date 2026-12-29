"""Fetch exact ICRS J2000 coordinates, proper motions, & parallax from SIMBAD TAP (zero extra deps).

Run this ONCE on a machine with internet access to replace the rounded v0.3 J2000 star table
with machine-verified SIMBAD/Hipparcos values (especially critical for high-PM stars: Arcturus, Sirius, Procyon, Altair).

Usage:
  python scripts/fetch_simbad_icrs.py --out data/reference_stars_icrs_verified.csv
"""
import argparse
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

STARS = [
    ("Sirius",     "* alf CMa", "Alpha CMa", "al-Shi'ra al-Yamaniya", -1.44),
    ("Arcturus",   "* alf Boo", "Alpha Boo", "al-Simak al-Ramih",     -0.05),
    ("Vega",       "* alf Lyr", "Alpha Lyr", "al-Nasr al-Waqi'",       0.03),
    ("Capella",    "* alf Aur", "Alpha Aur", "al-'Ayyuq",              0.08),
    ("Rigel",      "* bet Ori", "Beta Ori",  "Rijl al-Jawza'",         0.12),
    ("Procyon",    "* alf CMi", "Alpha CMi", "al-Shi'ra al-Shamiya",   0.40),
    ("Betelgeuse", "* alf Ori", "Alpha Ori", "Yad al-Jawza'",          0.45),
    ("Altair",     "* alf Aql", "Alpha Aql", "al-Nasr al-Ta'ir",       0.76),
    ("Aldebaran",  "* alf Tau", "Alpha Tau", "al-Dabaran",             0.87),
    ("Spica",      "* alf Vir", "Alpha Vir", "al-Simak al-A'zal",      0.98),
    ("Antares",    "* alf Sco", "Alpha Sco", "Qalb al-'Aqrab",         1.00),
    ("Deneb",      "* alf Cyg", "Alpha Cyg", "Dhanab al-Dajaja",       1.20),
    ("Regulus",    "* alf Leo", "Alpha Leo", "Qalb al-Asad",           1.35),
    ("Fomalhaut",  "* alf PsA", "Alpha PsA", "Fam al-Hut",             1.16),
]

TAP_URL = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"


def query_simbad(simbad_id: str) -> dict:
    adql = (
        "SELECT basic.main_id, basic.ra, basic.dec, basic.pmra, basic.pmdec, basic.plx_value "
        "FROM ident JOIN basic ON ident.oidref = basic.oid "
        f"WHERE ident.id = '{simbad_id}'"
    )
    params = urllib.parse.urlencode({"request": "doQuery", "lang": "adql", "format": "json", "query": adql})
    with urllib.request.urlopen(f"{TAP_URL}?{params}", timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if not payload.get("data"):
        raise RuntimeError(f"No SIMBAD hit for {simbad_id}")
    row = payload["data"][0]
    return {"main_id": row[0], "ra_j2000_deg": row[1], "dec_j2000_deg": row[2],
            "pm_ra_cosdec_mas_yr": row[3], "pm_dec_mas_yr": row[4], "parallax_mas": row[5]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/reference_stars_icrs_verified.csv")
    args = p.parse_args()
    rows = []
    for name, sid, bayer, arabic, vmag in STARS:
        rec = query_simbad(sid)
        print(f"Fetched {name:11s}: RA={rec['ra_j2000_deg']:.6f} Dec={rec['dec_j2000_deg']:.6f} "
              f"pmRA*={rec['pm_ra_cosdec_mas_yr']} pmDec={rec['pm_dec_mas_yr']} mas/yr")
        rows.append([name, bayer, arabic, vmag, rec["ra_j2000_deg"], rec["dec_j2000_deg"],
                     rec["pm_ra_cosdec_mas_yr"], rec["pm_dec_mas_yr"], rec["parallax_mas"], rec["main_id"]])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["star_name", "bayer_designation", "traditional_arabic_name", "v_mag",
                    "ra_j2000_deg", "dec_j2000_deg", "pm_ra_cosdec_mas_yr", "pm_dec_mas_yr", "parallax_mas", "simbad_id"])
        w.writerows(rows)
    print(f"Saved {len(rows)} SIMBAD-verified stars to {out_path}")


if __name__ == "__main__":
    main()
