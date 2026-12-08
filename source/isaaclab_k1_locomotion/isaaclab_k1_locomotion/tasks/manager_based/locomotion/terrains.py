# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""K1 用の不整地 (起伏の最大値を保証するランダム凹凸地形) 定義。"""

from __future__ import annotations

from dataclasses import MISSING

import numpy as np
import scipy.interpolate as interpolate
import trimesh

from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh
from isaaclab.utils import configclass


def _edge_profile(num_nodes: int, half: float, rng: np.random.Generator, corner: float) -> np.ndarray:
    profile = rng.uniform(-half, half, size=num_nodes)
    profile[0] = profile[-1] = corner
    return profile


def bounded_random_uneven_terrain(
    difficulty: float, cfg: HfBoundedRandomUnevenTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """``downsampled_scale`` 間隔でランダム高さを置き、滑らかに補間した凹凸地形を生成する。

    - 起伏 (最高点 - 最低点) は ``cfg.max_height * difficulty`` 以下に収まる
      (3 次スプラインのオーバーシュートは補間後のクリップで抑える)。
    - IsaacLab 標準の ``height_field_to_mesh`` はタイル外周に高さ 0 の平らな縁を付けるため使わない。
      代わりにタイル外周の格子点を全タイル共通の固定プロファイル (``edge_seed`` から生成,
      上下・左右で同一) にすることで、隣接タイルの境界の高さが完全に一致し、
      平地の隙間も段差も無く不整地が連続する。
    """
    amplitude = float(cfg.max_height) * float(difficulty)
    half = 0.5 * amplitude
    edge_half = min(0.5 * float(cfg.edge_height), half)

    width_pixels = int(round(cfg.size[0] / cfg.horizontal_scale)) + 1
    length_pixels = int(round(cfg.size[1] / cfg.horizontal_scale)) + 1
    width_coarse = max(int(round(cfg.size[0] / cfg.downsampled_scale)), 1) + 1
    length_coarse = max(int(round(cfg.size[1] / cfg.downsampled_scale)), 1) + 1

    coarse = np.random.uniform(-half, half, size=(width_coarse, length_coarse))
    # shared, periodic boundary so that neighbouring tiles meet seamlessly
    edge_rng = np.random.default_rng(cfg.edge_seed)
    corner = edge_rng.uniform(-edge_half, edge_half)
    profile_x = _edge_profile(width_coarse, edge_half, edge_rng, corner)
    profile_y = _edge_profile(length_coarse, edge_half, edge_rng, corner)
    coarse[:, 0] = coarse[:, -1] = profile_x
    coarse[0, :] = coarse[-1, :] = profile_y

    x = np.linspace(0.0, 1.0, width_coarse)
    y = np.linspace(0.0, 1.0, length_coarse)
    k = min(3, width_coarse - 1, length_coarse - 1)
    spline = interpolate.RectBivariateSpline(x, y, coarse, kx=k, ky=k)
    heights = spline(np.linspace(0.0, 1.0, width_pixels), np.linspace(0.0, 1.0, length_pixels))
    heights = np.clip(heights, -half, half)
    # edge values must not depend on this tile's difficulty
    for edge in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]):
        heights[edge] = np.clip(heights[edge], -edge_half, edge_half)
    heights = np.rint(heights / cfg.vertical_scale).astype(np.int16)

    vertices, triangles = convert_height_field_to_mesh(heights, cfg.horizontal_scale, cfg.vertical_scale, None)
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles)
    x1, x2 = (int((cfg.size[0] * 0.5 + d) / cfg.horizontal_scale) for d in (-1.0, 1.0))
    y1, y2 = (int((cfg.size[1] * 0.5 + d) / cfg.horizontal_scale) for d in (-1.0, 1.0))
    origin_z = np.max(heights[x1:x2, y1:y2]) * cfg.vertical_scale
    origin = np.array([0.5 * cfg.size[0], 0.5 * cfg.size[1], origin_z])
    return [mesh], origin


@configclass
class HfBoundedRandomUnevenTerrainCfg(HfTerrainBaseCfg):
    """最大起伏を保証し、タイル間に平地の縁を作らないランダム凹凸地形の設定。"""

    function = bounded_random_uneven_terrain

    border_width: float = 0.0
    """未使用 (タイル外周に平らな縁は付けない)。"""

    max_height: float = MISSING
    """difficulty=1.0 のときの最大起伏 (最高点 - 最低点) [m]。"""

    edge_height: float = MISSING
    """タイル外周 (全タイル共通) の起伏 [m]。最小 difficulty の起伏以下にすること。"""

    edge_seed: int = 0
    """タイル外周プロファイルの乱数シード (全タイル共通)。"""

    downsampled_scale: float = 0.1
    """ランダム高さを置く格子間隔 [m] (>= horizontal_scale)。小さいほど凹凸が細かく急になる。"""


def make_uneven_terrain_generator_cfg(
    max_height: float,
    difficulty_range: tuple[float, float] = (0.5, 1.0),
    downsampled_scale: float = 0.1,
    num_rows: int = 10,
    num_cols: int = 10,
) -> TerrainGeneratorCfg:
    """最大起伏 ``max_height`` [m] の不整地を敷き詰めた TerrainGeneratorCfg を作る。

    curriculum=False なので各タイルの difficulty は ``difficulty_range`` から一様サンプルされ、
    タイル毎の起伏は ``max_height * difficulty`` (最大でも ``max_height``) になる。
    タイル同士は平地の隙間無しで連続する (外周プロファイルは最小 difficulty の起伏で全タイル共通)。
    ``border_width`` は敷き詰め全体の外側に付く平地 (IsaacLab 標準) で、タイル間には入らない。
    """
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=5.0,
        num_rows=num_rows,
        num_cols=num_cols,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=None,
        difficulty_range=difficulty_range,
        use_cache=False,
        curriculum=False,
        sub_terrains={
            "uneven": HfBoundedRandomUnevenTerrainCfg(
                proportion=1.0,
                max_height=max_height,
                downsampled_scale=downsampled_scale,
                edge_height=max_height * min(difficulty_range),
            ),
        },
    )
