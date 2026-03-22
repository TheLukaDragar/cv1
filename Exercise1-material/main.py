"""
Run from this directory so imports resolve:

    cd Exercise1-material
    python main.py
"""

import numpy as np
import matplotlib.pyplot as plt

from ex1_utils import rotate_image, show_flow
from of_methods import lucas_kanade, horn_schunck


def demo_rotated_noise():
    """Required sanity check from the exercise handout."""
    im1 = np.random.rand(200, 200).astype(np.float32)
    im2 = im1.copy()
    im2 = rotate_image(im2, -1)

    U_lk, V_lk = lucas_kanade(im1, im2, 3)
    U_hs, V_hs = horn_schunck(im1, im2, 1000, 0.5)

    fig1, ((ax1_11, ax1_12), (ax1_21, ax1_22)) = plt.subplots(2, 2)
    ax1_11.imshow(im1)
    ax1_12.imshow(im2)
    show_flow(U_lk, V_lk, ax1_21, type="angle")
    show_flow(U_lk, V_lk, ax1_22, type="field", set_aspect=True)
    fig1.suptitle("Lucas–Kanade optical flow")

    fig2, ((ax2_11, ax2_12), (ax2_21, ax2_22)) = plt.subplots(2, 2)
    ax2_11.imshow(im1)
    ax2_12.imshow(im2)
    show_flow(U_hs, V_hs, ax2_21, type="angle")
    show_flow(U_hs, V_hs, ax2_22, type="field", set_aspect=True)
    fig2.suptitle("Horn–Schunck optical flow")

    plt.show()


if __name__ == "__main__":
    try:
        demo_rotated_noise()
    except NotImplementedError as err:
        print("Finish implementing of_methods.py first.\n", err)
