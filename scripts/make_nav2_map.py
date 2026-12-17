#!/usr/bin/env python3
"""Write a furniture-free Nav2 map of the sim hallway: walls + navigation guard from their meshes, on the grid of
hallway_sim_v7.yaml. Layout variants move the furniture, so the static map must not contain it; the costmap
obstacle layer sees furniture through the LiDAR, as in a real building.
Output: maps/hallway_arch.pgm + maps/hallway_arch.yaml (new files; the robot package is untouched).
"""
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hsgvla.paths import load_maps  # noqa: E402

if __name__ == "__main__":
    slam, arch = load_maps()
    img = np.full(arch.free.shape, 205, np.uint8)
    img[arch.free] = 254
    # occupied = wall cells that touch the free region (thin walls, like a SLAM map), unknown elsewhere
    from scipy import ndimage
    border = ndimage.binary_dilation(arch.free, iterations=2) & ~arch.free
    img[border] = 0
    out = Path(__file__).resolve().parent.parent / "maps"
    out.mkdir(exist_ok=True)
    Image.fromarray(img).save(out / "hallway_arch.pgm")
    cfg = dict(image="hallway_arch.pgm", mode="trinary", resolution=slam.res, origin=[slam.ox, slam.oy, 0.0],
               negate=0, occupied_thresh=0.65, free_thresh=0.25)
    (out / "hallway_arch.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(out / "hallway_arch.yaml", "free m2:", round(arch.free.sum() * slam.res ** 2, 1))
