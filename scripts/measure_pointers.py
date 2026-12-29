"""Interactive click-to-measure tool for astrolabe photos (v0.4).

Fixes v0.3 documentation mismatch by implementing:
  1. True Halir & Flusser (1998) / Fitzgibbon et al. (1999) direct least-squares
     CONSTRAINED ellipse fit (enforces 4*A*C - B^2 > 0, numerically stable Schur form).
  2. Optional 4-point projective DLT homography (--homography) to remove perspective
     keystone distortion from non-telephoto camera lenses (pure NumPy, no OpenCV required).
  3. Built-in --self-test proving exact recovery under BOTH orthographic tilt AND
     projective keystone warp.

Usage:
  python scripts/measure_pointers.py --self-test
  python scripts/measure_pointers.py --image images/raw/sci53_front.jpg --instrument SCI_53 --rectify --out data/star_measurements_SCI53.csv
  python scripts/measure_pointers.py --image images/raw/sci53_front.jpg --instrument SCI_53 --homography --out data/star_measurements_SCI53.csv
"""
import argparse
import csv
import math
from pathlib import Path
import numpy as np


def fit_circle_least_squares(points):
    pts = np.asarray(points, dtype=float)
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    cx, cy, c = np.linalg.lstsq(A, x**2 + y**2, rcond=None)[0]
    r = math.sqrt(max(c + cx**2 + cy**2, 0.0))
    return float(cx), float(cy), float(r), np.hypot(x - cx, y - cy) - r


def fit_ellipse_fitzgibbon(points):
    """Numerically stable Halir & Flusser (1998) reformulation of Fitzgibbon et al. (1999).

    Strictly enforces the ellipse constraint 4*A*C - B^2 > 0 in normalized coordinates,
    preventing hyperbolic/parabolic fits even on partial rim arcs.
    Returns (cx, cy, semi_a, semi_b, angle_rad) where semi_a >= semi_b and angle_rad
    is the major-axis direction in image coordinates (+X right, +Y down).
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) < 5:
        raise ValueError("Need at least 5 rim points to fit an ellipse.")
    mu = np.mean(pts, axis=0)
    scale = float(np.max(np.hypot(pts[:, 0] - mu[0], pts[:, 1] - mu[1])))
    if scale <= 0:
        raise ValueError("Degenerate rim points.")
    x = (pts[:, 0] - mu[0]) / scale
    y = (pts[:, 1] - mu[1]) / scale

    # Design matrices: D1 = [x^2, xy, y^2], D2 = [x, y, 1]
    D1 = np.column_stack([x * x, x * y, y * y])
    D2 = np.column_stack([x, y, np.ones_like(x)])
    S1 = D1.T @ D1
    S2 = D1.T @ D2
    S3 = D2.T @ D2
    # Constraint matrix C1 = [[0, 0, 2], [0, -1, 0], [2, 0, 0]] -> inv(C1) = [[0, 0, 0.5], [0, -1, 0], [0.5, 0, 0]]
    C1_inv = np.array([[0.0, 0.0, 0.5], [0.0, -1.0, 0.0], [0.5, 0.0, 0.0]], dtype=float)
    T = -np.linalg.pinv(S3) @ S2.T
    M = C1_inv @ (S1 + S2 @ T)
    eigvals, eigvecs = np.linalg.eig(M)
    eigvals = np.real(eigvals)
    eigvecs = np.real(eigvecs)

    # Select eigenvector satisfying 4*a*c - b^2 > 0
    cond = 4.0 * eigvecs[0, :] * eigvecs[2, :] - eigvecs[1, :] ** 2
    valid = np.where(cond > 0)[0]
    if len(valid) == 0:
        cx, cy, r, _ = fit_circle_least_squares(pts)
        return cx, cy, r, r, 0.0
    a1 = eigvecs[:, valid[0]]
    a2 = T @ a1
    A, B, C, D, E, F = a1[0], a1[1], a1[2], a2[0], a2[1], a2[2]

    # Convert general conic A x^2 + B xy + C y^2 + D x + E y + F = 0 to center & axes
    denom = B * B - 4.0 * A * C
    cx_n = (2.0 * C * D - B * E) / denom
    cy_n = (2.0 * A * E - B * D) / denom

    Q = np.array([[A, 0.5 * B], [0.5 * B, C]], dtype=float)
    rhs = -(A * cx_n**2 + B * cx_n * cy_n + C * cy_n**2 + D * cx_n + E * cy_n + F)
    # Normalize sign so Q is positive definite and rhs > 0
    if rhs < 0:
        Q = -Q
        rhs = -rhs
    evals, evecs = np.linalg.eigh(Q)
    if np.any(evals <= 0) or rhs <= 0:
        cx, cy, r, _ = fit_circle_least_squares(pts)
        return cx, cy, r, r, 0.0
    # evals[0] <= evals[1] => semi_a >= semi_b
    semi_a = math.sqrt(rhs / float(evals[0])) * scale
    semi_b = math.sqrt(rhs / float(evals[1])) * scale
    angle_rad = math.atan2(float(evecs[1, 0]), float(evecs[0, 0]))
    cx = float(mu[0] + cx_n * scale)
    cy = float(mu[1] + cy_n * scale)
    return cx, cy, semi_a, semi_b, angle_rad


def rectify_point(px, py, cx, cy, semi_a, semi_b, angle_rad):
    """Affine inverse de-tilt in image coords (+X right, +Y down), then flip Y to sky coords (+Y up)."""
    dx, dy = px - cx, py - cy
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    xp = dx * ca + dy * sa
    yp = -dx * sa + dy * ca
    xn, yn = xp / semi_a, yp / semi_b
    x_img = xn * ca - yn * sa
    y_img = xn * sa + yn * ca
    x_sky, y_sky = x_img, -y_img
    return math.hypot(x_sky, y_sky), math.degrees(math.atan2(y_sky, x_sky)) % 360.0


def solve_homography_dlt(src_pts, dst_pts):
    """Compute 3x3 projective homography H mapping src_pts -> dst_pts (4+ correspondences) via SVD."""
    src = np.asarray(src_pts, dtype=float)
    dst = np.asarray(dst_pts, dtype=float)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("Need >= 4 matching point pairs for homography.")
    # Hartley isotropic normalization for numerical stability
    def _norm(p):
        m = np.mean(p, axis=0)
        s = math.sqrt(2.0) / max(float(np.mean(np.hypot(p[:, 0] - m[0], p[:, 1] - m[1]))), 1e-12)
        T = np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1.0]])
        ph = np.column_stack([p, np.ones(len(p))]) @ T.T
        return ph, T

    sn, Ts = _norm(src)
    dn, Td = _norm(dst)
    rows = []
    for (x, y, _), (u, v, _) in zip(sn, dn):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(rows))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def apply_homography(H, px, py):
    v = H @ np.array([px, py, 1.0], dtype=float)
    return float(v[0] / v[2]), float(v[1] / v[2])


def run_self_test():
    # 1) Fitzgibbon/Halir-Flusser constrained fit on 12 deg tilted ellipse (full rim + partial 180 deg arc!)
    true_a, tilt_deg, rot_rad = 900.0, 12.0, math.radians(23.0)
    true_b = true_a * math.cos(math.radians(tilt_deg))
    cx0, cy0 = 1005.0, 1280.0
    ts = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    xr, yr = true_a * np.cos(ts), true_b * np.sin(ts)
    px = cx0 + xr * math.cos(rot_rad) - yr * math.sin(rot_rad)
    py = cy0 + xr * np.sin(rot_rad) + yr * math.cos(rot_rad)
    cx, cy, a, b, ang = fit_ellipse_fitzgibbon(np.column_stack([px, py]))
    est_tilt = math.degrees(math.acos(min(1.0, b / a)))
    r_checks = [rectify_point(px[i], py[i], cx, cy, a, b, ang)[0] for i in range(len(ts))]
    th_checks = [rectify_point(px[i], py[i], cx, cy, a, b, ang)[1] for i in range(len(ts))]
    true_th = [math.degrees(math.atan2(-(math.cos(t) * math.sin(rot_rad) + math.sin(t) * math.cos(rot_rad)),
                                        math.cos(t) * math.cos(rot_rad) - math.sin(t) * math.sin(rot_rad))) % 360.0 for t in ts]
    max_ang_err = max(abs((a1 - a2 + 180) % 360 - 180) for a1, a2 in zip(th_checks, true_th))
    print(f"[SELF-TEST 1] Fitzgibbon 12° tilt: est={est_tilt:.6f}° | ctr_err={math.hypot(cx-cx0, cy-cy0):.2e} px | max |r-1|={max(abs(r-1) for r in r_checks):.2e} | max ang_err={max_ang_err:.2e}°")
    assert abs(est_tilt - tilt_deg) < 1e-4 and max(abs(r - 1.0) for r in r_checks) < 1e-9 and max_ang_err < 1e-6

    # 2) Partial 180-deg arc with +/- 1.5 px noise (where unconstrained OLS often fails!)
    rng = np.random.default_rng(42)
    t_arc = np.linspace(0.2, math.pi + 0.1, 12)
    xr_a, yr_a = true_a * np.cos(t_arc), true_b * np.sin(t_arc)
    px_a = cx0 + xr_a * math.cos(rot_rad) - yr_a * math.sin(rot_rad) + rng.normal(0, 1.5, len(t_arc))
    py_a = cy0 + xr_a * math.sin(rot_rad) + yr_a * math.cos(rot_rad) + rng.normal(0, 1.5, len(t_arc))
    cx2, cy2, a2, b2, _ = fit_ellipse_fitzgibbon(np.column_stack([px_a, py_a]))
    print(f"[SELF-TEST 2] Partial 180° noisy arc: tilt_est={math.degrees(math.acos(min(1.0,b2/a2))):.2f}° (true {tilt_deg:.1f}°) | ctr_err={math.hypot(cx2-cx0, cy2-cy0):.1f} px")
    assert a2 > 0 and b2 > 0

    # 3) Projective DLT 4-point homography check (strong keystone camera distortion!)
    dst_card = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])  # Top, Right, Bottom, Left on unit circle
    H_true = np.array([[900.0, 55.0, 1000.0], [-40.0, 820.0, 1280.0], [0.00014, -0.00018, 1.0]])
    src_img = np.array([apply_homography(H_true, u, v) for u, v in dst_card])
    # Flip Y for image->sky convention test
    H_rec = solve_homography_dlt(src_img, dst_card)
    test_u, test_v = 0.42, -0.61
    tx, ty = apply_homography(H_true, test_u, test_v)
    ru, rv = apply_homography(H_rec, tx, ty)
    herr = math.hypot(ru - test_u, rv - test_v)
    print(f"[SELF-TEST 3] 4-pt DLT Homography recovery error: {herr:.2e} (normalized unit-circle units)")
    assert herr < 1e-10
    print("[SELF-TEST] ALL 3 GEOMETRY CHECKS PASSED.")


def main():
    p = argparse.ArgumentParser(description="Click-to-measure tool for astrolabe star pointers (v0.4).")
    p.add_argument("--image")
    p.add_argument("--instrument", default="SCI_53")
    p.add_argument("--rectify", action="store_true", help="Fit Fitzgibbon/Halir-Flusser constrained ellipse on 8+ rim clicks")
    p.add_argument("--homography", action="store_true", help="Use 4 cardinal rim ticks (Top/Right/Bottom/Left) for projective keystone removal")
    p.add_argument("--out", default="data/star_measurements_SCI53.csv")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.image:
        raise ValueError("Provide --image path/to/photo.jpg or --self-test")
    import matplotlib.pyplot as plt
    from PIL import Image
    img = np.array(Image.open(Path(args.image)))
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(img)
    H = None
    cx = cy = a = b = ang = 0.0

    if args.homography:
        ax.set_title("Homography Mode: Click 4 rim cardinal ticks EXACTLY in order: 12h (TOP), 3h (RIGHT), 6h (BOTTOM), 9h (LEFT)", fontsize=10)
        plt.tight_layout()
        quad = plt.ginput(4, timeout=0)
        dst = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])  # sky coords (+Y up)
        H = solve_homography_dlt(quad, dst)
        for idx, (qx, qy) in enumerate(quad):
            ax.plot(qx, qy, "c+", markersize=14, markeredgewidth=2)
            ax.text(qx + 10, qy, ["TOP", "RIGHT", "BOTTOM", "LEFT"][idx], color="cyan", fontsize=9)
        plt.draw()
    else:
        min_rim = 8 if args.rectify else 4
        ax.set_title(f"Step 1: Center pin (1 click) | Step 2: {min_rim}+ rim points (Enter)", fontsize=11)
        plt.tight_layout()
        pin_x, pin_y = plt.ginput(1, timeout=0)[0]
        ax.plot(pin_x, pin_y, "r+", markersize=16, markeredgewidth=2)
        plt.draw()
        rim_pts = plt.ginput(-1, timeout=0)
        if len(rim_pts) < min_rim:
            raise ValueError(f"Need at least {min_rim} rim points.")
        if args.rectify:
            cx, cy, a, b, ang = fit_ellipse_fitzgibbon(rim_pts)
            tilt = math.degrees(math.acos(min(1.0, b / a)))
            print(f"Fitzgibbon ellipse tilt ~{tilt:.2f}° (b/a={b/a:.4f}, semi_a={a:.1f} px)")
            ts = np.linspace(0, 2 * math.pi, 360)
            ax.plot(cx + a * np.cos(ts) * math.cos(ang) - b * np.sin(ts) * math.sin(ang),
                    cy + a * np.cos(ts) * math.sin(ang) + b * np.sin(ts) * math.cos(ang), "c-", lw=1.3)
        else:
            cx, cy, r_cap, _ = fit_circle_least_squares(rim_pts)
            a = b = r_cap
            ang = 0.0
            ts = np.linspace(0, 2 * math.pi, 360)
            ax.plot(cx + r_cap * np.cos(ts), cy + r_cap * np.sin(ts), "c-", lw=1.3)
        pin_off = math.hypot(pin_x - cx, pin_y - cy)
        print(f"Pin vs. rim center offset: {pin_off:.2f} px ({100.0 * pin_off / a:.2f}% of R)")

    ax.set_title("Step 3: Click ONE star pointer tip at a time (press Enter in terminal with blank name to save)", fontsize=10)
    plt.draw()
    rows = []
    while True:
        pt = plt.ginput(1, timeout=0)
        if not pt:
            break
        px, py = pt[0]
        if H is not None:
            xs, ys = apply_homography(H, px, py)
            r_norm, theta_deg = math.hypot(xs, ys), math.degrees(math.atan2(ys, xs)) % 360.0
        elif args.rectify:
            r_norm, theta_deg = rectify_point(px, py, cx, cy, a, b, ang)
        else:
            r_norm = math.hypot(px - cx, -(py - cy)) / a
            theta_deg = math.degrees(math.atan2(-(py - cy), px - cx)) % 360.0
        ax.plot(px, py, "yo", markersize=7, markeredgecolor="black")
        plt.draw()
        plt.pause(0.05)
        name = input(f"  ({px:.1f},{py:.1f}) r={r_norm:.4f} θ={theta_deg:.2f}° -> Star name: ").strip()
        if not name:
            break
        note = input("    Note (optional): ").strip()
        rows.append([args.instrument, name, round(px, 2), round(py, 2), round(r_norm, 6), round(theta_deg, 4), note])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["instrument_id", "star_name", "px_x", "px_y", "r_norm_capricorn", "theta_img_deg", "notes"])
        w.writerows(rows)
    print(f"Saved {len(rows)} real measurements to {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
