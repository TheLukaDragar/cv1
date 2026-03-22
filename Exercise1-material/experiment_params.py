from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ex1_utils import rotate_image, show_flow
from of_methods import horn_schunck, lucas_kanade

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(0)
im1 = rng.random((200, 200)).astype(np.float32)
im2 = rotate_image(im1.copy(), -1)

fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.8), dpi=140)

for j, n in enumerate((3, 7, 15)):
    u, v = lucas_kanade(im1, im2, n, sigma=1.0, use_harris=False)
    show_flow(u, v, axes[0, j], type="angle")
    axes[0, j].set_title(f"LK $n$={n}")
    axes[0, j].axis("off")

iters = 500
for j, lam in enumerate((0.05, 0.5, 2.0)):
    u, v = horn_schunck(im1, im2, iters, lam, sigma=1.0)
    show_flow(u, v, axes[1, j], type="angle")
    axes[1, j].set_title(f"HS $\\lambda$={lam}, {iters} iters")
    axes[1, j].axis("off")

fig.suptitle("Same pair: rotated noise ($-1^\\circ$)")
fig.tight_layout()
path = OUT / "params_lk_hs.png"
fig.savefig(path, bbox_inches="tight")
plt.close(fig)
print("saved", path)
