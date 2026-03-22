import numpy as np

from ex1_utils import gaussderiv, gausssmooth
import cv2

# Horn–Schunck neighbor averaging kernel (residual Laplacian / discrete Laplacian stencil)
_LD_KERNEL = np.array([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float64)



def box_sum(img, kernel):
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REPLICATE)

def lucas_kanade(im1, im2, n, sigma=1.0, use_harris=True, harris_k=0.05, harris_thresh=0.0):
    im1 = np.asarray(im1, dtype=np.float64)
    im2 = np.asarray(im2, dtype=np.float64)

    im1 = gausssmooth(im1, sigma)
    im2 = gausssmooth(im2, sigma)
    Ix1, Iy1 = gaussderiv(im1, sigma)
    Ix2, Iy2 = gaussderiv(im2, sigma)

    Ix = 0.5 * Ix1 + 0.5 * Ix2
    Iy = 0.5 * Iy1 + 0.5 * Iy2

    It = im2 - im1

    kernel = np.ones((n, n), dtype=np.float64)

    Sxx = box_sum(Ix * Ix, kernel)
    Syy = box_sum(Iy * Iy, kernel)
    Sxy = box_sum(Ix * Iy, kernel)
    D = Sxx * Syy - Sxy * Sxy

    Sxt = box_sum(Ix * It, kernel)
    Syt = box_sum(Iy * It, kernel)
    num_u = -(Syy * Sxt - Sxy * Syt)
    num_v = -(Sxx * Syt - Sxy * Sxt)

    eps = 1e-9
    good = np.abs(D) >= eps
    if use_harris:
        R = D - harris_k * (Sxx + Syy) ** 2
        good = good & (R > harris_thresh)

    u = np.zeros_like(D)
    v = np.zeros_like(D)
    u[good] = num_u[good] / D[good]
    v[good] = num_v[good] / D[good]
    return u, v


lucaskanade = lucas_kanade


def horn_schunck(im1, im2, n_iters, lmbd, sigma=1.0, u_init=None, v_init=None):
    im1 = np.asarray(im1, dtype=np.float64)
    im2 = np.asarray(im2, dtype=np.float64)
    h, w = im1.shape
    u = np.zeros((h, w), dtype=np.float64)
    v = np.zeros((h, w), dtype=np.float64)
    if u_init is not None and v_init is not None:
        u = np.asarray(u_init, dtype=np.float64).copy()
        v = np.asarray(v_init, dtype=np.float64).copy()

    im1 = gausssmooth(im1, sigma)
    im2 = gausssmooth(im2, sigma)
    Ix1, Iy1 = gaussderiv(im1, sigma)
    Ix2, Iy2 = gaussderiv(im2, sigma)
    Ix = 0.5 * Ix1 + 0.5 * Ix2
    Iy = 0.5 * Iy1 + 0.5 * Iy2
    It = im2 - im1

    for _ in range(n_iters):
        ua = cv2.filter2D(u, -1, _LD_KERNEL, borderType=cv2.BORDER_REPLICATE)
        va = cv2.filter2D(v, -1, _LD_KERNEL, borderType=cv2.BORDER_REPLICATE)
        P = Ix * ua + Iy * va + It
        D = lmbd + Ix**2 + Iy**2
        u = ua - Ix * P / D
        v = va - Iy * P / D

    return u, v


hornschunck = horn_schunck
