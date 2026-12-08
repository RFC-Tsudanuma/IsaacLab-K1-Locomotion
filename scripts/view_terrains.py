"""IsaacLab 標準の height_field 地形と K1 用自作不整地を GUI で並べて見比べるビューア。

列 (y 方向) が地形の種類、行 (x 方向) が difficulty (手前ほど易しい → 奥ほど難しい)。
列と地形名の対応はコンソールに表示される。

例:
    python scripts/view_terrains.py
    python scripts/view_terrains.py --terrains random_uniform uneven10cm uneven20cm uneven30cm
    python scripts/view_terrains.py --difficulty_range 1.0 1.0 --num_rows 3
    # 標準 random_uniform と自作 uneven を 0.1/0.2/0.3 m で並べて見比べる
    python scripts/view_terrains.py --terrains random_uniform10cm uneven10cm random_uniform20cm uneven20cm \
        random_uniform30cm uneven30cm
    # ランダム凹凸の格子間隔 0.1 m と 0.5 m を見比べる
    python scripts/view_terrains.py --terrains random_uniform uneven30cm --downsampled_scales 0.1 0.5
"""

import argparse

from isaaclab.app import AppLauncher

TERRAIN_NAMES = [
    "random_uniform",
    "random_uniform10cm",
    "random_uniform20cm",
    "random_uniform30cm",
    "pyramid_slope",
    "pyramid_slope_inv",
    "pyramid_stairs",
    "pyramid_stairs_inv",
    "discrete_obstacles",
    "wave",
    "stepping_stones",
    "uneven10cm",
    "uneven20cm",
    "uneven30cm",
]

parser = argparse.ArgumentParser(description="Compare IsaacLab height-field terrains with the K1 uneven terrains.")
parser.add_argument("--terrains", nargs="+", choices=TERRAIN_NAMES, default=TERRAIN_NAMES, help="表示する地形 (列順)。")
parser.add_argument("--num_rows", type=int, default=5, help="difficulty の段数 (行数)。")
parser.add_argument(
    "--difficulty_range", type=float, nargs=2, default=(0.5, 1.0), help="difficulty の範囲 (学習時は 0.5 1.0)。"
)
parser.add_argument(
    "--compare_height", type=float, default=0.3, help="標準地形の高さ系パラメータの上限 [m] (自作不整地との比較用)。"
)
parser.add_argument(
    "--downsampled_scales",
    type=float,
    nargs="+",
    default=[0.1],
    help="random_uniform / uneven* の格子間隔 [m] (>= 0.1)。複数指定すると間隔ごとに列を並べる。",
)
parser.add_argument("--color_scheme", choices=["height", "random", "none"], default="height", help="地形の色付け。")
parser.add_argument("--seed", type=int, default=0, help="地形生成の乱数シード。")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.terrains as terrain_gen  # noqa: E402
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporter, TerrainImporterCfg  # noqa: E402

from isaaclab_k1_locomotion.tasks.manager_based.locomotion.terrains import (  # noqa: E402
    HfBoundedRandomUnevenTerrainCfg,
)


HORIZONTAL_SCALE = 0.1
SCALED_TERRAINS = (
    "random_uniform",
    "random_uniform10cm",
    "random_uniform20cm",
    "random_uniform30cm",
    "uneven10cm",
    "uneven20cm",
    "uneven30cm",
)


def build_sub_terrains(names: list[str], h: float, min_difficulty: float, scales: list[float]) -> dict:
    def uneven(max_height: float, ds: float) -> HfBoundedRandomUnevenTerrainCfg:
        return HfBoundedRandomUnevenTerrainCfg(
            max_height=max_height, edge_height=max_height * min_difficulty, downsampled_scale=ds
        )

    def random_uniform(height: float, ds: float) -> terrain_gen.HfRandomUniformTerrainCfg:
        return terrain_gen.HfRandomUniformTerrainCfg(
            noise_range=(-0.5 * height, 0.5 * height), noise_step=0.01, downsampled_scale=ds
        )

    factories = {
        "random_uniform": lambda ds: random_uniform(h, ds),
        "random_uniform10cm": lambda ds: random_uniform(0.1, ds),
        "random_uniform20cm": lambda ds: random_uniform(0.2, ds),
        "random_uniform30cm": lambda ds: random_uniform(0.3, ds),
        "pyramid_slope": lambda: terrain_gen.HfPyramidSlopedTerrainCfg(slope_range=(0.0, 0.4), platform_width=2.0),
        "pyramid_slope_inv": lambda: terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            slope_range=(0.0, 0.4), platform_width=2.0
        ),
        "pyramid_stairs": lambda: terrain_gen.HfPyramidStairsTerrainCfg(
            step_height_range=(0.05, min(h, 0.2)), step_width=0.3, platform_width=2.0
        ),
        "pyramid_stairs_inv": lambda: terrain_gen.HfInvertedPyramidStairsTerrainCfg(
            step_height_range=(0.05, min(h, 0.2)), step_width=0.3, platform_width=2.0
        ),
        "discrete_obstacles": lambda: terrain_gen.HfDiscreteObstaclesTerrainCfg(
            obstacle_width_range=(0.5, 2.0), obstacle_height_range=(0.05, h), num_obstacles=40, platform_width=2.0
        ),
        "wave": lambda: terrain_gen.HfWaveTerrainCfg(amplitude_range=(0.05, 0.5 * h), num_waves=4),
        "stepping_stones": lambda: terrain_gen.HfSteppingStonesTerrainCfg(
            stone_height_max=0.0, stone_width_range=(0.5, 1.0), stone_distance_range=(0.1, 0.3), holes_depth=-1.0
        ),
        "uneven10cm": lambda ds: uneven(0.1, ds),
        "uneven20cm": lambda ds: uneven(0.2, ds),
        "uneven30cm": lambda ds: uneven(0.3, ds),
    }
    sub_terrains = {}
    for name in names:
        if name in SCALED_TERRAINS:
            variants = {f"{name} (ds={ds:g}m)": (lambda ds=ds: factories[name](ds)) for ds in scales}
        else:
            variants = {name: factories[name]}
        for column, factory in variants.items():
            cfg = factory()
            cfg.proportion = 1.0
            sub_terrains[column] = cfg
    return sub_terrains


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device=args_cli.device))
    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    light_cfg.func("/World/Light", light_cfg)

    scales = list(dict.fromkeys(args_cli.downsampled_scales))
    if min(scales) < HORIZONTAL_SCALE:
        raise ValueError(f"--downsampled_scales must be >= horizontal scale ({HORIZONTAL_SCALE} m): {scales}")
    sub_terrains = build_sub_terrains(
        list(dict.fromkeys(args_cli.terrains)), args_cli.compare_height, min(args_cli.difficulty_range), scales
    )
    names = list(sub_terrains)
    tile = 8.0
    generator_cfg = TerrainGeneratorCfg(
        seed=args_cli.seed,
        size=(tile, tile),
        border_width=2.0,
        num_rows=args_cli.num_rows,
        num_cols=len(names),
        horizontal_scale=HORIZONTAL_SCALE,
        vertical_scale=0.005,
        slope_threshold=None,
        difficulty_range=tuple(args_cli.difficulty_range),
        use_cache=False,
        curriculum=True,
        color_scheme=args_cli.color_scheme,
        sub_terrains=sub_terrains,
    )
    importer_cfg = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="generator", terrain_generator=generator_cfg, num_envs=1
    )
    if args_cli.color_scheme != "none":
        importer_cfg.visual_material = None
    TerrainImporter(importer_cfg)

    width_y = tile * len(names)
    length_x = tile * args_cli.num_rows
    lo, hi = args_cli.difficulty_range
    print("\n[view_terrains] 列 (y 方向) と地形の対応:", flush=True)
    for i, name in enumerate(names):
        y0 = -0.5 * width_y + i * tile
        print(f"  col {i:2d}: y = {y0:6.1f} .. {y0 + tile:6.1f} m  {name}", flush=True)
    print("[view_terrains] 行 (x 方向, 手前 → 奥) と difficulty:", flush=True)
    for r in range(args_cli.num_rows):
        x0 = -0.5 * length_x + r * tile
        d0 = lo + (hi - lo) * r / args_cli.num_rows
        d1 = lo + (hi - lo) * (r + 1) / args_cli.num_rows
        print(f"  row {r:2d}: x = {x0:6.1f} .. {x0 + tile:6.1f} m  difficulty {d0:.2f}..{d1:.2f}", flush=True)
    print(
        "  * uneven*: 最大起伏 = 名前の値 × difficulty / random_uniform*: difficulty は無視 (全行同じ設定)\n",
        flush=True,
    )

    sim.set_camera_view(eye=[-0.5 * length_x - 6.0, -0.5 * width_y - 6.0, 10.0], target=[0.0, 0.0, 0.0])
    sim.reset()
    while simulation_app.is_running():
        sim.step()


if __name__ == "__main__":
    main()
    simulation_app.close()
