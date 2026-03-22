from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ex1_utils import rotate_image, show_flow
from of_methods import horn_schunck, lucas_kanade

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)


def run_pair(im1, im2, name):
    u1, v1 = lucas_kanade(im1, im2, 5)
    u2, v2 = horn_schunck(im1, im2, 400, 0.5)

    fig, ax = plt.subplots(3, 2, figsize=(5.5, 7.5))
    ax[0, 0].imshow(im1, cmap="gray")
    ax[0, 0].set_title("I1")
    ax[0, 0].axis("off")
    ax[0, 1].imshow(im2, cmap="gray")
    ax[0, 1].set_title("I2")
    ax[0, 1].axis("off")
    show_flow(u1, v1, ax[1, 0], type="angle")
    ax[1, 0].set_title("LK angle")
    show_flow(u2, v2, ax[1, 1], type="angle")
    ax[1, 1].set_title("HS angle")
    show_flow(u1, v1, ax[2, 0], type="field", set_aspect=True)
    ax[2, 0].set_title("LK vectors")
    show_flow(u2, v2, ax[2, 1], type="field", set_aspect=True)
    ax[2, 1].set_title("HS vectors")

    fig.suptitle(name)
    fig.tight_layout()
    path = OUT / (name.lower().replace(" ", "_") + ".png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("saved", path)


h, w = 200, 200
rng = np.random.default_rng(0)

a = rng.random((h, w)).astype(np.float32)
b = rotate_image(a.copy(), -1)
run_pair(a, b, "noise rotate")

a = rng.random((h, w)).astype(np.float32)
b = np.roll(a.copy(), 4, axis=1)
run_pair(a, b, "noise shift")

c = 16
yy, xx = np.mgrid[0:h, 0:w]
a = ((xx // c + yy // c) % 2).astype(np.float32)
b = np.roll(np.roll(a.copy(), 3, 0), -2, 1)
run_pair(a, b, "checker shift")
