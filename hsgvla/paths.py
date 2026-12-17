"""Read-only inputs from the robot package. Nothing under ROBOT_PKG is ever written by this project."""
from pathlib import Path

import os
ROBOT_PKG = Path(os.environ.get("HSG_ROBOT_PKG", "/home/binh/Downloads/skid_robot_v2"))
WORLD = ROBOT_PKG / "src/description/worlds/hallway_manual_v7_fixed.world"   # the world gz_skid_launch.py loads
SIM_MAP = ROBOT_PKG / "src/mapping/map/t2_sim/hallway_sim_v7.yaml"
ASSETS = ROBOT_PKG / "sim_assets/models"
WALL_MESHES = [ASSETS / "hallway_g0a_architecture/meshes/walls.obj",
               ASSETS / "g0b_navigation_guard/meshes/navigation_guard.obj"]


def load_maps():
    from .occupancy import OccMap, architecture_map
    import os
    if os.environ.get("HSG_MAP") == "real":       # real-building benchmark (scripts/build_real_variants.py)
        m = OccMap(Path(__file__).resolve().parent.parent / "data/bench_real/map.yaml")
        return m, m
    slam = OccMap(SIM_MAP)
    return slam, architecture_map(slam, WALL_MESHES)
