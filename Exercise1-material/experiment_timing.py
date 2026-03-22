import time

import cv2
import numpy as np

from ex1_utils import rotate_image
from of_methods import horn_schunck, lucas_kanade


def rmse(u1, v1, u2, v2):
    return float(np.sqrt(np.mean((u1 - u2) ** 2 + (v1 - v2) ** 2)))


def median_time(fn, repeat=5):
    times = []
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times))


def rotation_flow_gt(h, w, angle_deg):
    """
    Geometric (u,v) on the im1 grid: pixel (jj,ii) in im1 lands at (jj+u, ii+v) in im2,
    matching cv2.warpAffine(..., getRotationMatrix2D(..., angle_deg, 1)).
    jj = column (x), ii = row (y), y down.
    """
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    a, b, tx = m[0]
    c0, d0, ty = m[1]
    jj, ii = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    det = a * d0 - b * c0
    inv00, inv01 = d0 / det, -b / det
    inv10, inv11 = -c0 / det, a / det
    rhs0 = jj - tx
    rhs1 = ii - ty
    xd = inv00 * rhs0 + inv01 * rhs1
    yd = inv10 * rhs0 + inv11 * rhs1
    u_gt = xd - jj
    v_gt = yd - ii
    return u_gt, v_gt


rng = np.random.default_rng(0)
im1 = rng.random((200, 200)).astype(np.float32)
angle = -1.0
im2 = rotate_image(im1.copy(), angle)

h, w = im1.shape
u_gt, v_gt = rotation_flow_gt(h, w, angle)

lmbd = 0.5
sigma = 1.0
n_lk = 5

(u_lk, v_lk), t_lk = median_time(
    lambda: lucas_kanade(im1, im2, n_lk, sigma=sigma, use_harris=False), repeat=7
)

(u_1000, v_1000), t_hs1000 = median_time(
    lambda: horn_schunck(im1, im2, 1000, lmbd, sigma=sigma), repeat=3
)

(u_200c, v_200c), t_200_cold = median_time(
    lambda: horn_schunck(im1, im2, 200, lmbd, sigma=sigma), repeat=5
)

(u_200w, v_200w), t_200_warm_hs = median_time(
    lambda: horn_schunck(
        im1, im2, 200, lmbd, sigma=sigma, u_init=u_lk, v_init=v_lk
    ),
    repeat=5,
)

t_combo = t_lk + t_200_warm_hs

print("Setup: 200x200 noise, rotate %+g deg (same as rotate_image), lambda=%.2f" % (angle, lmbd))
print()
print("Timing (median of repeats, ms):")
print("  Lucas-Kanade (n=%d):     %8.1f" % (n_lk, t_lk * 1000))
print("  Horn-Schunck 1000 it:   %8.1f" % (t_hs1000 * 1000))
print("  Horn-Schunck 200 cold:  %8.1f" % (t_200_cold * 1000))
print("  Horn-Schunck 200 warm:  %8.1f  (init from LK)" % (t_200_warm_hs * 1000))
print("  LK + HS warm total:     %8.1f" % (t_combo * 1000))
print()
print("RMSE vs geometric GT (analytic rotation flow):")
print("  LK:            %.6f" % rmse(u_gt, v_gt, u_lk, v_lk))
print("  HS 1000 cold:  %.6f" % rmse(u_gt, v_gt, u_1000, v_1000))
print("  HS 200 cold:   %.6f" % rmse(u_gt, v_gt, u_200c, v_200c))
print("  HS 200 warm:   %.6f" % rmse(u_gt, v_gt, u_200w, v_200w))
print()
print("Speedup LK+HS(200 warm) vs HS(1000 cold): ~%.2fx" % (t_hs1000 / t_combo))
