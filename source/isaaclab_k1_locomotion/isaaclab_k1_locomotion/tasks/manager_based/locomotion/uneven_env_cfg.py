# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""K1 不整地 (最大起伏 0.1 / 0.2 / 0.3 m) 歩行環境。

平地環境 (K1FlatEnvCfg) をそのまま継承し、トルク制御 (JointEffortAction)・報酬・観測・コマンド・
カリキュラムは平地と同一にしている。観測次元も平地と同じ (height_scan は観測に入れない) ため、
平地で学習した checkpoint から不整地へそのまま追加学習 (連続学習) できる。

平地版との差分:
- 地形を最大起伏 ``max_height`` のランダム凹凸地形にする (terrains.py)。
- ワールド z を使っていた報酬/終了判定を「地面からの相対高さ」に置き換える。
  - base_height_penalty / base_height 終了: 胴体直下の RayCaster (height_scanner) の平均地面高さ基準
  - foot_clearance: 各足直下の RayCaster (left/right_foot_scanner) の最高地点基準
- use_height_scan_obs=True の派生 (Uneven10cm-Scan) だけは、胴体まわりの地形高さ (terrain_scanner) を
  policy/critic 観測に追加する (観測次元が変わるため平地 checkpoint からは再開できない)。
"""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from .flat_env_cfg import K1FlatEnvCfg
from .mdp.rewards import lin_vel_x_shortfall, no_forward_progress, track_ang_vel_z_world_exp_progress_gated
from .mdp.terminations import root_height_below_minimum_terrain
from .terrains import make_uneven_terrain_generator_cfg
from .velocity_env_cfg import MySceneCfg


def _ground_scanner_cfg(body_name: str, size: list[float], resolution: float) -> RayCasterCfg:
    """指定 body の真上 20 m から真下にレイを飛ばし地面高さを測る RayCaster (報酬/終了判定専用)。"""
    return RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + body_name,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=resolution, size=size),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class K1UnevenSceneCfg(MySceneCfg):
    """足直下の地面高さを測る RayCaster を追加したシーン。"""

    left_foot_scanner = _ground_scanner_cfg("left_foot_link", size=[0.15, 0.05], resolution=0.05)
    right_foot_scanner = _ground_scanner_cfg("right_foot_link", size=[0.15, 0.05], resolution=0.05)
    terrain_scanner: RayCasterCfg | None = None
    """ポリシー観測用の足元地形スキャナ (use_height_scan_obs=True のときだけ生成)。"""


@configclass
class K1UnevenEnvCfg(K1FlatEnvCfg):
    """不整地環境の基底クラス。サブクラスで ``max_terrain_height`` [m] を指定する。"""

    scene: K1UnevenSceneCfg = K1UnevenSceneCfg(num_envs=4096, env_spacing=2.5)

    max_terrain_height: float = 0.1
    """地面の最大起伏 (最高点 - 最低点) [m]。"""

    terrain_difficulty_range: tuple[float, float] = (0.5, 1.0)
    """タイル毎の起伏 = max_terrain_height * U(difficulty_range)。上限が max_terrain_height になる。"""

    terrain_downsampled_scale: float = 0.1
    """ランダム高さを置く間隔 [m]。0.1 (= horizontal_scale, IsaacLab 標準) は頂点毎に独立なギザギザ地形。"""

    lin_vel_x_range: tuple[float, float] | None = None
    """前後目標速度の範囲 [m/s]。None なら平地と同じ (0.0, 1.0)。"""

    use_height_scan_obs: bool = False
    """True: 胴体まわりの地形高さ (RayCaster) を policy/critic 観測に追加する。観測次元が変わるため平地 checkpoint は使えない。"""

    height_scan_size: tuple[float, float] = (0.8, 0.5)
    """地形スキャン範囲 [m] (前後, 左右)。胴体 (yaw 方向) 中心。"""

    height_scan_resolution: float = 0.05
    """地形スキャンのレイ間隔 [m]。"""

    def __post_init__(self):
        super().__post_init__()

        if self.lin_vel_x_range is not None:
            self.commands.base_velocity.ranges.lin_vel_x = self.lin_vel_x_range

        # --- 地形 ---
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = make_uneven_terrain_generator_cfg(
            max_height=self.max_terrain_height,
            difficulty_range=self.terrain_difficulty_range,
            downsampled_scale=self.terrain_downsampled_scale,
        )
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None

        # --- 地面高さ計測用センサ (観測には入れない: 平地ポリシーと観測次元を揃えて連続学習可能にする) ---
        self.scene.height_scanner = _ground_scanner_cfg("Trunk", size=[0.4, 0.4], resolution=0.1)
        self.observations.policy.height_scan = None
        sensors = [self.scene.height_scanner, self.scene.left_foot_scanner, self.scene.right_foot_scanner]
        if self.use_height_scan_obs:
            # 観測は 49 次元の後ろに追加される (mdp/symmetry.py がレイ配置から左右反転を自動計算する)
            self.scene.terrain_scanner = _ground_scanner_cfg(
                "Trunk", size=list(self.height_scan_size), resolution=self.height_scan_resolution
            )
            sensors.append(self.scene.terrain_scanner)
            self.observations.policy.height_scan = ObsTerm(
                func=mdp.height_scan,
                params={"sensor_cfg": SceneEntityCfg("terrain_scanner")},
                noise=Unoise(n_min=-0.02, n_max=0.02),
                clip=(-1.0, 1.0),
            )
            self.observations.critic.height_scan = ObsTerm(
                func=mdp.height_scan,
                params={"sensor_cfg": SceneEntityCfg("terrain_scanner")},
                clip=(-1.0, 1.0),
            )
        step_dt = self.decimation * self.sim.dt
        for sensor in sensors:
            sensor.update_period = step_dt

        # --- ワールド z 基準の報酬/終了判定を地面相対に置き換える ---
        self.rewards.base_height_penalty.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        self.rewards.foot_clearance.params["left_foot_sensor_cfg"] = SceneEntityCfg("left_foot_scanner")
        self.rewards.foot_clearance.params["right_foot_sensor_cfg"] = SceneEntityCfg("right_foot_scanner")
        self.terminations.base_height = DoneTerm(
            func=root_height_below_minimum_terrain,
            params={"minimum_height": 0.35, "sensor_cfg": SceneEntityCfg("height_scanner")},
        )


@configclass
class K1Uneven10cmEnvCfg(K1UnevenEnvCfg):
    max_terrain_height: float = 0.1


@configclass
class K1Uneven20cmEnvCfg(K1UnevenEnvCfg):
    max_terrain_height: float = 0.2


@configclass
class K1Uneven30cmEnvCfg(K1UnevenEnvCfg):
    max_terrain_height: float = 0.3


@configclass
class K1Uneven20cmVx04EnvCfg(K1Uneven20cmEnvCfg):
    """最大起伏 0.2 m・前後目標速度 0.0〜0.4 m/s (低速なら歩けるかの検証用)。"""

    lin_vel_x_range: tuple[float, float] | None = (0.0, 0.4)


@configclass
class K1Uneven30cmVx04EnvCfg(K1Uneven30cmEnvCfg):
    """最大起伏 0.3 m・前後目標速度 0.0〜0.4 m/s (低速なら歩けるかの検証用)。"""

    lin_vel_x_range: tuple[float, float] | None = (0.0, 0.4)


def _apply_no_stall_rewards(cfg: K1UnevenEnvCfg) -> None:
    """前進指令があるのに静止・その場旋回する局所解を罰する報酬に変更する (NoStall 派生用)。

    Vx04 では「転倒しやすい地形では立ってその場旋回するほうが得」になり、方策が静止に収束した。
    1) 前進速度の不足量に比例する罰、2) 前進していない状態の罰、3) 旋回追従報酬を前進達成率でゲート。
    """
    min_cmd = cfg.no_stall_min_command
    cfg.rewards.lin_vel_x_shortfall = RewTerm(
        func=lin_vel_x_shortfall,
        weight=cfg.lin_vel_x_shortfall_weight,
        params={"command_name": "base_velocity", "min_command": min_cmd},
    )
    cfg.rewards.no_forward_progress = RewTerm(
        func=no_forward_progress,
        weight=cfg.no_forward_progress_weight,
        params={
            "command_name": "base_velocity",
            "min_command": min_cmd,
            "progress_threshold": cfg.no_forward_progress_threshold,
        },
    )
    cfg.rewards.track_ang_vel_z_exp.func = track_ang_vel_z_world_exp_progress_gated
    cfg.rewards.track_ang_vel_z_exp.params["min_command"] = min_cmd


@configclass
class K1Uneven20cmVx04NoStallEnvCfg(K1Uneven20cmVx04EnvCfg):
    """最大起伏 0.2 m・前後目標速度 0.0〜0.4 m/s + 静止/その場旋回の罰 (地形と指令範囲は Vx04 と同一)。"""

    no_stall_min_command: float = 0.1
    """指令 vx がこれより大きい env だけ罰/ゲートを適用する [m/s]。"""

    lin_vel_x_shortfall_weight: float = -4.0
    no_forward_progress_weight: float = -1.0
    no_forward_progress_threshold: float = 0.25
    """実 vx が指令 vx のこの倍率未満なら「前進していない」とみなす。"""

    def __post_init__(self):
        super().__post_init__()
        _apply_no_stall_rewards(self)


@configclass
class K1Uneven30cmVx04NoStallEnvCfg(K1Uneven20cmVx04NoStallEnvCfg):
    """最大起伏 0.3 m・前後目標速度 0.0〜0.4 m/s + 静止/その場旋回の罰。"""

    max_terrain_height: float = 0.3


@configclass
class K1Uneven10cmScanEnvCfg(K1Uneven10cmEnvCfg):
    """最大起伏 0.1 m + 足元の地形高さ観測 (RayCaster)。観測次元が平地と異なるためスクラッチ学習用。"""

    use_height_scan_obs: bool = True


@configclass
class K1Uneven30cmScanEnvCfg(K1Uneven30cmEnvCfg):
    """最大起伏 0.3 m + 足元の地形高さ観測 (RayCaster)。観測次元が平地と異なるためスクラッチ学習用。"""

    use_height_scan_obs: bool = True


def _apply_play_settings(cfg: K1UnevenEnvCfg) -> None:
    cfg.scene.num_envs = 50
    cfg.scene.env_spacing = 2.5
    cfg.scene.terrain.terrain_generator.num_rows = 5
    cfg.scene.terrain.terrain_generator.num_cols = 5
    cfg.observations.policy.enable_corruption = False
    cfg.events.base_external_force_torque = None
    cfg.events.push_robot = None


@configclass
class K1Uneven10cmEnvCfg_PLAY(K1Uneven10cmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_play_settings(self)


@configclass
class K1Uneven20cmEnvCfg_PLAY(K1Uneven20cmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_play_settings(self)


@configclass
class K1Uneven30cmEnvCfg_PLAY(K1Uneven30cmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_play_settings(self)


@configclass
class K1Uneven20cmVx04EnvCfg_PLAY(K1Uneven20cmVx04EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_play_settings(self)


@configclass
class K1Uneven30cmVx04EnvCfg_PLAY(K1Uneven30cmVx04EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_play_settings(self)


@configclass
class K1Uneven20cmVx04NoStallEnvCfg_PLAY(K1Uneven20cmVx04NoStallEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_play_settings(self)


@configclass
class K1Uneven30cmVx04NoStallEnvCfg_PLAY(K1Uneven30cmVx04NoStallEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_play_settings(self)


@configclass
class K1Uneven10cmScanEnvCfg_PLAY(K1Uneven10cmScanEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_play_settings(self)


@configclass
class K1Uneven30cmScanEnvCfg_PLAY(K1Uneven30cmScanEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_play_settings(self)
