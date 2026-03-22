from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ex1_utils import show_flow
from of_methods import lucas_kanade

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

h, w = 200, 200
rng = np.random.default_rng(42)
im1 = np.zeros((h, w), np.float32)
im1[:, w // 2 :] = rng.random((h, w // 2)).astype(np.float32)
im2 = np.roll(im1.copy(), 3, axis=1)

u0, v0 = lucas_kanade(im1, im2, 5, use_harris=False)
u1, v1 = lucas_kanade(im1, im2, 5, use_harris=True)

fig, ax = plt.subplots(2, 2, figsize=(6, 6))
ax[0, 0].imshow(im1, cmap="gray")
ax[0, 0].set_title("I1 (left flat, right noise)")
ax[0, 0].axis("off")
ax[0, 1].imshow(im2, cmap="gray")
ax[0, 1].set_title("I2 shifted")
ax[0, 1].axis("off")
show_flow(u0, v0, ax[1, 0], type="field", set_aspect=True)
ax[1, 0].set_title("LK, D only")
show_flow(u1, v1, ax[1, 1], type="field", set_aspect=True)
ax[1, 1].set_title("LK + Harris (R>0)")
fig.tight_layout()
fig.savefig(OUT / "harris_lk_compare.png", dpi=120)
plt.close(fig)
print("saved", OUT / "harris_lk_compare.png")
