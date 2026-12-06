# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy
import math
import os
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs.mdp import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import GREEN_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DiscreteVelocityCommand(UniformVelocityCommand):
    """lin_vel_x / lin_vel_y / ang_vel_z を一様離散格子からサンプリングする速度コマンド。

    各軸について ``cfg.ranges`` の ``(low, high)`` と ``*_resolution`` から
    格子点 ``{low, low+r, low+2r, ..., high}`` を生成し、その中から一様に選ぶ。
    resolution が ``None`` または非正の場合は連続一様サンプリングにフォールバックする。
    """

    cfg: "DiscreteVelocityCommandCfg"

    def _sample_axis(self, n: int, vel_range: tuple[float, float], resolution: float | None) -> torch.Tensor:
        low, high = float(vel_range[0]), float(vel_range[1])
        if resolution is None or resolution <= 0.0:
            return torch.empty(n, device=self.device).uniform_(low, high)
        if high <= low:
            return torch.full((n,), low, device=self.device)
        num_bins = int(round((high - low) / resolution)) + 1
        if num_bins <= 1:
            return torch.full((n,), low, device=self.device)
        idx = torch.randint(0, num_bins, (n,), device=self.device)
        values = low + idx.to(torch.float32) * resolution
        return values.clamp_(low, high)

    def _resample_command(self, env_ids: Sequence[int]):
        n = len(env_ids)
        r = torch.empty(n, device=self.device)
        self.vel_command_b[env_ids, 0] = self._sample_axis(n, self.cfg.ranges.lin_vel_x, self.cfg.lin_vel_x_resolution)
        self.vel_command_b[env_ids, 1] = self._sample_axis(n, self.cfg.ranges.lin_vel_y, self.cfg.lin_vel_y_resolution)
        self.vel_command_b[env_ids, 2] = self._sample_axis(n, self.cfg.ranges.ang_vel_z, self.cfg.ang_vel_z_resolution)
        if self.cfg.heading_command:
            self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
            self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
        self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs


@configclass
class DiscreteVelocityCommandCfg(UniformVelocityCommandCfg):
    """離散速度コマンド（軸ごとの resolution で格子化）の設定クラス。"""

    class_type: type = DiscreteVelocityCommand

    lin_vel_x_resolution: float | None = None
    lin_vel_y_resolution: float | None = None
    ang_vel_z_resolution: float | None = None


class ExtremeVelocityCommand(UniformVelocityCommand):
    """一様サンプリングに「レンジ端の組み合わせ」サンプリングを混ぜる速度コマンド。

    最適制御などの上位プランナはコマンド範囲の上限付近を多用するが、一様サンプリング
    では「vx・vy が同時に上限付近」「その状態で大きな旋回」のような角 (corner) の
    組み合わせはほとんど出現せず、その領域で転倒しやすいポリシーになる。

    このコマンドは確率 ``cfg.extreme_prob`` で resample を「extreme モード」にする:
      - lin_vel_x / lin_vel_y の各成分を、符号ランダムで ``|v| ∈ [extreme_frac*max, max]``
        から引く (現在の ``cfg.ranges`` を参照するのでカリキュラムの範囲拡張に追従)
      - heading target を現在の機体 yaw から ``extreme_heading_err_range`` [rad] だけ
        離した方位に置き、heading 制御則 (stiffness×err を ang_vel_z 範囲で clip) が
        飽和 yaw コマンドを出す状態を作る
      - extreme に選ばれた env は standing 抽選から除外する

    ``extreme_prob=0.0`` (既定) では完全に ``UniformVelocityCommand`` と同一の挙動。
    カリキュラム (``extreme_command_curriculum``) が学習後半で prob を上げる。
    """

    cfg: "ExtremeVelocityCommandCfg"

    def __init__(self, cfg: "ExtremeVelocityCommandCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)
        # 着地時歩幅メトリクス (2026-08-25): 足が接地した瞬間の「着地足 − 支持足」の
        # コマンド方向距離を記録し、エピソード内の着地平均を Metrics/.../stride_touchdown
        # として出す。歩幅誘導報酬 (feet_stride_length) が実際に歩幅を伸ばしているかの
        # 検証用で、報酬値ではなく実測歩幅そのものを見る。
        self.metrics["stride_touchdown"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["stride_touchdown_fast"] = torch.zeros(self.num_envs, device=self.device)
        self._stride_sum = torch.zeros(self.num_envs, device=self.device)
        self._stride_cnt = torch.zeros(self.num_envs, device=self.device)
        self._stride_fast_sum = torch.zeros(self.num_envs, device=self.device)
        self._stride_fast_cnt = torch.zeros(self.num_envs, device=self.device)
        self._stride_ids: tuple[list[int], list[int]] | None = None

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = slice(None)
        # 着地サンプルが 1 つも無い env (停止・低速・早期転倒) を平均に含めると値が
        # 希釈されるので、サンプルのある env だけで平均を取り直す
        masked = {}
        for name, s, c in (
            ("stride_touchdown", self._stride_sum, self._stride_cnt),
            ("stride_touchdown_fast", self._stride_fast_sum, self._stride_fast_cnt),
        ):
            cnt = c[env_ids]
            has = cnt > 0
            if has.any():
                masked[name] = (s[env_ids][has] / cnt[has]).mean().item()
        extras = super().reset(env_ids)
        # サンプル無しの reset ではキーごと落とす (NaN を返すと logger 側の平均が NaN に汚染される)
        for name in ("stride_touchdown", "stride_touchdown_fast"):
            extras.pop(name, None)
        extras.update(masked)
        for buf in (self._stride_sum, self._stride_cnt, self._stride_fast_sum, self._stride_fast_cnt):
            buf[env_ids] = 0.0
        return extras

    def _update_metrics(self):
        super()._update_metrics()
        sensor = self._env.scene.sensors.get("contact_forces")
        if sensor is None:
            return
        if self._stride_ids is None:
            sensor_ids, names = sensor.find_bodies(".*_foot_link")
            robot_ids = [self.robot.find_bodies(n)[0][0] for n in names]
            self._stride_ids = (sensor_ids, robot_ids)
        sensor_ids, robot_ids = self._stride_ids
        # 遊脚 0.1 s 以上の後の接地のみ「着地」とみなす (接地中のバウンド再接触を除外)
        first = sensor.compute_first_contact(self._env.step_dt)[:, sensor_ids]  # [N, 2]
        first = first & (sensor.data.last_air_time[:, sensor_ids] > 0.1)

        speed = torch.norm(self.vel_command_b[:, :2], dim=1)
        cmd_dir = self.vel_command_b[:, :2] / speed.clamp(min=1e-6).unsqueeze(1)
        base_pos_w = self.robot.data.root_pos_w[:, :3]
        quat_yaw = math_utils.yaw_quat(self.robot.data.root_quat_w)
        rel = [
            math_utils.quat_apply_inverse(quat_yaw, self.robot.data.body_pos_w[:, i, :3] - base_pos_w)[:, :2]
            for i in robot_ids
        ]
        gap01 = ((rel[0] - rel[1]) * cmd_dir).sum(dim=1)
        # 着地した足を先頭に取った「着地足 − 支持足」距離。両足同時着地は片側のみ数える。
        stride = torch.where(first[:, 0], gap01, -gap01)
        hit = (first[:, 0] | first[:, 1]) & (speed > 0.1)
        self._stride_sum += torch.where(hit, stride, torch.zeros_like(stride))
        self._stride_cnt += hit.float()
        self.metrics["stride_touchdown"] = self._stride_sum / self._stride_cnt.clamp(min=1.0)
        # 前後高速コマンド (|vx|>1.0, |vy|<0.3) 時のみの前後方向着地歩幅: 歩幅誘導の効果は
        # ここに出る。横歩きは「踏み出し→引き寄せ」で引き寄せ側の歩幅が負になるため除外。
        vx, vy = self.vel_command_b[:, 0], self.vel_command_b[:, 1]
        gap_x = (rel[0][:, 0] - rel[1][:, 0]) * torch.sign(vx)
        stride_x = torch.where(first[:, 0], gap_x, -gap_x)
        hit_fast = hit & (vx.abs() > 1.0) & (vy.abs() < 0.3)
        self._stride_fast_sum += torch.where(hit_fast, stride_x, torch.zeros_like(stride))
        self._stride_fast_cnt += hit_fast.float()
        self.metrics["stride_touchdown_fast"] = self._stride_fast_sum / self._stride_fast_cnt.clamp(min=1.0)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        prob = float(self.cfg.extreme_prob)
        if prob <= 0.0:
            return
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        pick = torch.rand(ids.numel(), device=self.device) < prob
        if not pick.any():
            return
        ids = ids[pick]
        m = ids.numel()
        frac = float(self.cfg.extreme_frac)

        # lin_vel_x / lin_vel_y: 符号をランダムに選び、その側の端 [frac*|bound|, |bound|] から引く
        for col, rng in ((0, self.cfg.ranges.lin_vel_x), (1, self.cfg.ranges.lin_vel_y)):
            lo, hi = float(rng[0]), float(rng[1])
            pick_pos = torch.rand(m, device=self.device) < 0.5
            bound = torch.where(
                pick_pos,
                torch.full((m,), hi, device=self.device),
                torch.full((m,), lo, device=self.device),
            )
            u = torch.rand(m, device=self.device)
            self.vel_command_b[ids, col] = bound * (frac + (1.0 - frac) * u)

        # heading: 現在 yaw から大きく外した目標を与え、飽和 yaw コマンドを作る。
        # (heading_command=True の場合、実際の yaw コマンドは毎ステップ
        #  clip(stiffness * heading_err, ang_vel_z range) で再計算されるため、
        #  ang_vel_z を直接書いてもすぐ上書きされる。heading 側を動かすのが正)
        if self.cfg.heading_command:
            err_lo, err_hi = self.cfg.extreme_heading_err_range
            err_mag = torch.empty(m, device=self.device).uniform_(float(err_lo), float(err_hi))
            err_sign = torch.where(
                torch.rand(m, device=self.device) < 0.5,
                torch.ones(m, device=self.device),
                -torch.ones(m, device=self.device),
            )
            target = self.robot.data.heading_w[ids] + err_sign * err_mag
            self.heading_target[ids] = math_utils.wrap_to_pi(target)
            self.is_heading_env[ids] = True

        # extreme env は立ち止まり抽選から除外 (コマンドが 0 に上書きされるのを防ぐ)
        self.is_standing_env[ids] = False


@configclass
class ExtremeVelocityCommandCfg(UniformVelocityCommandCfg):
    """`ExtremeVelocityCommand` の設定クラス。"""

    class_type: type = ExtremeVelocityCommand

    extreme_prob: float = 0.0
    """resample を extreme モードにする確率 [0,1]。0 で通常の一様サンプリングと同一。"""

    extreme_frac: float = 0.7
    """extreme モードで引く線速度成分の大きさの下限 (レンジ端に対する割合)。"""

    extreme_heading_err_range: tuple[float, float] = (2.0, math.pi)
    """extreme モードで heading target を現在 yaw から離す角度 [rad] の範囲。
    stiffness 0.5・ang_vel_z 上限 1.0 の場合、誤差 2.0 rad 以上で yaw コマンドが飽和する。"""


class LateralVelocityCommand(ExtremeVelocityCommand):
    """横 (y) 方向の速度コマンドを重点的にサンプリングする速度コマンド (ゴールキーパー用)。

    ``ExtremeVelocityCommand`` の一様 + extreme corner サンプリングに加えて、
    確率 ``cfg.lateral_prob`` で resample を「lateral モード」にする:

      - lin_vel_y を符号ランダムで ``|vy| ∈ [lateral_frac*max, max]`` から引く
        (現在の ``cfg.ranges`` を参照するのでカリキュラムの y 範囲拡張に追従)
      - lin_vel_x は範囲を ``lateral_x_scale`` 倍に縮めた範囲から引き直す
        (横ステップ主体の状況を作る。0 にはしないので斜め移動も残る)
      - lateral に選ばれた env は standing 抽選から除外する

    extreme と lateral の両方に選ばれた env は lateral が後勝ちする (vy は上端域、
    vx は縮小域)。``lateral_prob=0.0`` (既定) では ``ExtremeVelocityCommand`` と同一挙動。
    """

    cfg: "LateralVelocityCommandCfg"

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        prob = float(self.cfg.lateral_prob)
        if prob <= 0.0:
            return
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        pick = torch.rand(ids.numel(), device=self.device) < prob
        if not pick.any():
            return
        ids = ids[pick]
        m = ids.numel()

        # lin_vel_y: 符号ランダムで上端域 [frac*|bound|, |bound|] から引く
        frac = float(self.cfg.lateral_frac)
        lo, hi = float(self.cfg.ranges.lin_vel_y[0]), float(self.cfg.ranges.lin_vel_y[1])
        pick_pos = torch.rand(m, device=self.device) < 0.5
        bound = torch.where(
            pick_pos,
            torch.full((m,), hi, device=self.device),
            torch.full((m,), lo, device=self.device),
        )
        u = torch.rand(m, device=self.device)
        self.vel_command_b[ids, 1] = bound * (frac + (1.0 - frac) * u)

        # lin_vel_x: 縮小レンジから引き直す
        x_scale = float(self.cfg.lateral_x_scale)
        x_lo, x_hi = float(self.cfg.ranges.lin_vel_x[0]), float(self.cfg.ranges.lin_vel_x[1])
        self.vel_command_b[ids, 0] = torch.empty(m, device=self.device).uniform_(
            x_lo * x_scale, x_hi * x_scale
        )

        # lateral env は立ち止まり抽選から除外 (コマンドが 0 に上書きされるのを防ぐ)
        self.is_standing_env[ids] = False


@configclass
class LateralVelocityCommandCfg(ExtremeVelocityCommandCfg):
    """`LateralVelocityCommand` の設定クラス。"""

    class_type: type = LateralVelocityCommand

    lateral_prob: float = 0.0
    """resample を lateral (横重視) モードにする確率 [0,1]。0 で ExtremeVelocityCommand と同一。"""

    lateral_frac: float = 0.6
    """lateral モードで引く lin_vel_y の大きさの下限 (レンジ端に対する割合)。"""

    lateral_x_scale: float = 0.4
    """lateral モードで lin_vel_x の範囲に掛ける縮小倍率。"""


class KickDirectionCommand(CommandTerm):
    """ワールド座標系で定義されたキック方向 (xy 単位ベクトル) を返すコマンド。

    各環境に対して `cfg.angle_range` から角度 θ を一様サンプリングし、
    `(cos θ, sin θ)` をワールド座標系のキック方向として保持する。
    """

    cfg: "KickDirectionCommandCfg"

    def __init__(self, cfg: "KickDirectionCommandCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)
        # ロボットの参照 (メトリック計算用)
        self.robot: Articulation = env.scene[cfg.asset_name]
        # ボールの参照 (矢印の可視化起点用)
        self.ball = env.scene[cfg.ball_name]
        # ワールド座標系の単位ベクトル (num_envs, 2)
        self.kick_dir_w = torch.zeros(self.num_envs, 2, device=self.device)
        self.kick_dir_w[:, 0] = 1.0  # 初期は +x
        # ヒストリ角度 (メトリック用)
        self.kick_angle_w = torch.zeros(self.num_envs, device=self.device)
        # メトリック
        self.metrics["angle_error"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        """(num_envs, 2) のワールド座標 xy 単位ベクトル。"""
        return self.kick_dir_w

    def _update_metrics(self):
        # ロボットの yaw を角度として取り出す: heading_w は world frame の x 軸からの yaw 角
        heading_w = self.robot.data.heading_w
        # 角度差をラップ
        diff = self.kick_angle_w - heading_w
        diff = torch.atan2(torch.sin(diff), torch.cos(diff))
        self.metrics["angle_error"] = torch.abs(diff)

    def _resample_command(self, env_ids: Sequence[int]):
        n = len(env_ids)
        if n == 0:
            return
        low, high = self.cfg.angle_range
        angles = torch.empty(n, device=self.device).uniform_(float(low), float(high))
        self.kick_angle_w[env_ids] = angles
        self.kick_dir_w[env_ids, 0] = torch.cos(angles)
        self.kick_dir_w[env_ids, 1] = torch.sin(angles)

    def _update_command(self):
        # ワールド座標系定義なので、毎ステップの再計算は不要。
        pass

    """
    可視化 (debug_vis=True のとき、ロボット頭上にキック方向の矢印を表示)。
    """

    def _set_debug_vis_impl(self, debug_vis: bool):
        # マーカーの表示/非表示を切り替える。
        if debug_vis:
            # 初回のみマーカーを生成。
            if not hasattr(self, "kick_dir_visualizer"):
                self.kick_dir_visualizer = VisualizationMarkers(self.cfg.goal_dir_visualizer_cfg)
            self.kick_dir_visualizer.set_visibility(True)
        else:
            if hasattr(self, "kick_dir_visualizer"):
                self.kick_dir_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # ボールが未初期化なら何もしない (de-init 時に data へアクセスできないため)。
        if not self.ball.is_initialized:
            return
        # 矢印の起点: ボールの少し上。
        arrow_pos_w = self.ball.data.root_pos_w.clone()
        arrow_pos_w[:, 2] += 0.3
        # ワールド座標 xy 単位ベクトルを矢印の scale / quaternion に変換。
        arrow_scale, arrow_quat = self._resolve_xy_dir_to_arrow(self.kick_dir_w)
        self.kick_dir_visualizer.visualize(arrow_pos_w, arrow_quat, arrow_scale)

    def _resolve_xy_dir_to_arrow(self, xy_dir: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ワールド座標系の xy 方向ベクトルを矢印の (scale, quaternion) に変換する。"""
        # マーカーのデフォルト scale。
        default_scale = self.kick_dir_visualizer.cfg.markers["arrow"].scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(xy_dir.shape[0], 1)
        # 方位角 (ワールド x 軸から) を計算。kick_dir_w は単位ベクトルなので向きのみ使う。
        heading_angle = torch.atan2(xy_dir[:, 1], xy_dir[:, 0])
        zeros = torch.zeros_like(heading_angle)
        # kick_dir_w はワールド座標系なので base quaternion を掛ける必要はない。
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        return arrow_scale, arrow_quat


@configclass
class KickDirectionCommandCfg(CommandTermCfg):
    """`KickDirectionCommand` の設定。"""

    class_type: type = KickDirectionCommand

    asset_name: str = MISSING
    """メトリック計算に使うロボット asset の名前。"""

    ball_name: str = "soccer_ball"
    """矢印の可視化起点に使うボール asset の名前。"""

    angle_range: tuple[float, float] = (-math.pi, math.pi)
    """サンプリングされる角度 θ (rad) のレンジ。ワールド座標 x 軸からの方位角。"""

    goal_dir_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/kick_direction"
    )
    """キック方向を示す矢印マーカーの設定 (デフォルトは緑の矢印)。"""

    goal_dir_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)


class TargetHeadingCommand(UniformVelocityCommand):
    """目標ヘディングまでの「残り角」をコマンドとして返す (その場高速回転タスク用)。

    歩行タスクのコマンドは ``(vx, vy, ωz)`` の速度指令だが、本コマンドは::

        command = [0, 0, wrap_to_pi(ψ_target - ψ_current) / π]     shape (num_envs, 3)

    を返す。次元を 3 のままにしているのは意図的で、観測 1 ステップ 49 次元という
    レイアウトが ``history_layout.py`` / ``mdp/symmetry.py`` /
    ``agents/history_policy_exporter.py`` / C++ デプロイ側に共有ハードコードされている
    ため、枠の「中身」だけを差し替えて既存資産をそのまま使う。

    この符号化が持つ性質:

    * **左右対称性がそのまま通る**: ``mdp/symmetry.py`` の ``vel_cmd`` 変換は符号
      ``(+1, -1, -1)``。左右反転で Δψ → -Δψ なので slot2 (符号 -1) と完全一致し、
      ゼロ 2 枠は符号不変。symmetry / history_layout の変更は不要。
    * **目標到達で ``||cmd||`` が 0 に落ちる**: 既存の「停止指令」ゲートが自然に発火する。
      ``phase_obs`` は ``||cmd[:, :3]|| < cmd_threshold`` で位相をゼロ化するので
      |Δψ| < 9° (閾値 0.05 の場合) で位相クロックが切れ、``_stand_still_boost`` が
      action 平滑ペナルティを強めて「目標で静かに止まる」ことを促す。
    * ``||cmd[:, :2]|| = 0`` なので ``compute_cmd_phase_freq`` は常に ``low_freq`` を返す。

    継承元の heading 制御則 (``ωz = clip(stiffness * Δψ)``) は**使わない**。
    P 則で ωz 参照値を作ると「加速 → 減速 → 目標で停止」の減速プロファイルを
    ポリシー側が設計できないため、残り角そのものを渡して任せる。
    """

    cfg: "TargetHeadingCommandCfg"

    def __init__(self, cfg: "TargetHeadingCommandCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)
        # 速度追従メトリクスは意味を失うので取り除き、回転タスク用に差し替える。
        self.metrics.pop("error_vel_xy", None)
        self.metrics.pop("error_vel_yaw", None)
        self.metrics["heading_error_deg"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["settle_time_s"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["time_in_target"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["success_rate"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["settled_speed"] = torch.zeros(self.num_envs, device=self.device)

        # 「その場」判定の基準位置 (コマンド発行時の xy)。base_xy_drift_l2 が参照する。
        self.origin_pos_w = torch.zeros(self.num_envs, 2, device=self.device)

        # --- 計測バッファ ---
        # コマンド単位 (再サンプリングごとにリセット)
        self._elapsed = torch.zeros(self.num_envs, device=self.device)
        self._settled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # エピソード単位 (reset でのみクリア)
        self._err_sum = torch.zeros(self.num_envs, device=self.device)
        self._step_cnt = torch.zeros(self.num_envs, device=self.device)
        self._in_target_cnt = torch.zeros(self.num_envs, device=self.device)
        self._settle_sum = torch.zeros(self.num_envs, device=self.device)
        self._settle_cnt = torch.zeros(self.num_envs, device=self.device)
        self._issued_cnt = torch.zeros(self.num_envs, device=self.device)
        self._settled_speed_sum = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        msg = "TargetHeadingCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tTurn angle range [rad]: {self.cfg.turn_angle_range}\n"
        msg += f"\tSuccess threshold [rad]: {self.cfg.success_threshold}"
        return msg

    """
    Properties
    """

    @property
    def heading_error(self) -> torch.Tensor:
        """``wrap_to_pi(ψ_target - ψ_current)`` [rad], shape ``(num_envs,)``。

        毎回 ``robot.data.heading_w`` を live 参照して計算し直すので、常に最新値になる。
        報酬側がこれを使うのは重要で、``ManagerBasedRLEnv.step`` は
        reward → reset → ``command_manager.compute`` の順に走るため、報酬計算時点の
        ``command_manager.get_command(...)`` は 1 ステップ古い値を返すため。
        """
        return math_utils.wrap_to_pi(self.heading_target - self.robot.data.heading_w)

    """
    Implementation specific functions.
    """

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = slice(None)
        # 一度も目標に到達しなかった env を平均に含めると settle_time が希釈されるので、
        # 到達サンプルのある env だけで平均を取り直す (ExtremeVelocityCommand と同じ方針)。
        masked: dict[str, float] = {}
        cnt = self._settle_cnt[env_ids]
        has = cnt > 0
        if has.any():
            masked["settle_time_s"] = (self._settle_sum[env_ids][has] / cnt[has]).mean().item()

        # エピソード累積バッファはここでクリアする。この後 super().reset() 内の
        # _resample が新しいコマンドを立てて _issued_cnt を 1 にするので、順序が重要。
        for buf in (
            self._err_sum,
            self._step_cnt,
            self._in_target_cnt,
            self._settle_sum,
            self._settle_cnt,
            self._issued_cnt,
            self._settled_speed_sum,
        ):
            buf[env_ids] = 0.0

        extras = super().reset(env_ids)
        # 到達サンプル無しの reset ではキーごと落とす (0 での希釈を防ぐ)
        extras.pop("settle_time_s", None)
        extras.update(masked)
        return extras

    def _update_metrics(self):
        # super() は呼ばない (速度誤差メトリクスを積まないため)。
        err = self.heading_error.abs()
        self._elapsed += self._env.step_dt
        self._err_sum += err
        self._step_cnt += 1.0

        in_target = err < float(self.cfg.success_threshold)
        self._in_target_cnt += in_target.float()
        # 「初めて目標圏内に入った時刻」= 到達時間。以降の出入りでは更新しない。
        newly_settled = in_target & (~self._settled)
        self._settled |= in_target
        self._settle_sum += torch.where(newly_settled, self._elapsed, torch.zeros_like(self._elapsed))
        self._settle_cnt += newly_settled.float()

        # 到達後の静止保持時間を保証する (2026-09-13)。
        #
        # 再サンプリング間隔は到達タイミングと無関係に引かれるので、間隔を長くしても
        # 「回転終了後に静止する時間」は保証できない (到達が遅ければ残り時間が足りない)。
        # 初到達を検出した時点で time_left の下限を hold_after_settle_s に引き上げ、
        # 必ずその秒数だけ「目標角で立ち続ける」状況を作る。
        #
        # 実機では回転後すぐ歩行ポリシーへ引き渡すが、引き渡し可能な安定姿勢に
        # 落ち着く動作自体は学習させる必要がある (MuJoCo 検証で判明)。
        #
        # NOTE: CommandTerm.compute() は _update_metrics → time_left -= dt →
        #       再サンプル判定 の順なので、ここで書けば同ステップの減算前に反映される。
        hold = float(getattr(self.cfg, "hold_after_settle_s", 0.0))
        if hold > 0.0 and bool(newly_settled.any()):
            self.time_left[newly_settled] = self.time_left[newly_settled].clamp(min=hold)

        # 到達中の実速度。「目標に着いた後ちゃんと止まっているか」の直接指標。
        settled_speed = torch.norm(self.robot.data.root_lin_vel_b[:, :2], dim=1)
        self._settled_speed_sum += torch.where(in_target, settled_speed, torch.zeros_like(settled_speed))

        denom = self._step_cnt.clamp(min=1.0)
        self.metrics["heading_error_deg"] = self._err_sum / denom * (180.0 / math.pi)
        self.metrics["time_in_target"] = self._in_target_cnt / denom
        self.metrics["settle_time_s"] = self._settle_sum / self._settle_cnt.clamp(min=1.0)
        self.metrics["success_rate"] = self._settle_cnt / self._issued_cnt.clamp(min=1.0)
        self.metrics["settled_speed"] = self._settled_speed_sum / self._in_target_cnt.clamp(min=1.0)

    def _resample_command(self, env_ids: Sequence[int]):
        # 継承元は cfg.ranges から (vx, vy, ωz) を引くが、本コマンドでは全て無視する。
        n = len(env_ids)
        if n == 0:
            return
        lo, hi = self.cfg.turn_angle_range
        # 回転量は「大きさ」を引いてから符号をランダムに付ける。こうすると
        # turn_angle_range の下限で「ほぼ 0 の目標」が出にくくなり、カリキュラムで
        # 上限だけを動かせば難易度が素直に上がる。
        magnitude = torch.empty(n, device=self.device).uniform_(float(lo), float(hi))
        sign = torch.where(
            torch.rand(n, device=self.device) < 0.5,
            torch.ones(n, device=self.device),
            -torch.ones(n, device=self.device),
        )
        self.heading_target[env_ids] = math_utils.wrap_to_pi(
            self.robot.data.heading_w[env_ids] + sign * magnitude
        )
        # 「その場」の基準位置を、このコマンドの発行時点で取り直す。
        self.origin_pos_w[env_ids] = self.robot.data.root_pos_w[env_ids, :2]

        # 継承元のフラグは参照しないが、play.py 等が触っても破綻しないよう整合させておく。
        self.is_heading_env[env_ids] = True
        self.is_standing_env[env_ids] = False

        # コマンド単位の計測をリセットし、発行回数を数える。
        self._elapsed[env_ids] = 0.0
        self._settled[env_ids] = False
        self._issued_cnt[env_ids] += 1.0

    def _update_command(self):
        # 継承元の P 則 (clip(stiffness * Δψ)) と standing ゼロ化は使わない。
        self.vel_command_b[:, 0] = 0.0
        self.vel_command_b[:, 1] = 0.0
        self.vel_command_b[:, 2] = self.heading_error / math.pi

    """
    可視化: 継承元は command[:, :2] (= 常に 0) で矢印を描くため長さ 0 になる。
    代わりに「目標ヘディング (緑)」と「現在ヘディング (青)」の向きを描く。
    """

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.5
        goal_scale, goal_quat = self._resolve_heading_to_arrow(
            self.heading_target, self.goal_vel_visualizer
        )
        cur_scale, cur_quat = self._resolve_heading_to_arrow(
            self.robot.data.heading_w, self.current_vel_visualizer
        )
        self.goal_vel_visualizer.visualize(base_pos_w, goal_quat, goal_scale)
        self.current_vel_visualizer.visualize(base_pos_w, cur_quat, cur_scale)

    def _resolve_heading_to_arrow(
        self, heading_w: torch.Tensor, visualizer: VisualizationMarkers
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ワールド yaw 角 [rad] を矢印の (scale, quaternion) に変換する。"""
        default_scale = visualizer.cfg.markers["arrow"].scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(heading_w.shape[0], 1)
        zeros = torch.zeros_like(heading_w)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_w)
        return arrow_scale, arrow_quat


@configclass
class TargetHeadingCommandCfg(UniformVelocityCommandCfg):
    """`TargetHeadingCommand` の設定クラス。

    ``ranges`` の ``lin_vel_x`` / ``lin_vel_y`` / ``ang_vel_z`` は
    ``_resample_command`` を完全に置き換えたため**未使用**。``configclass`` の
    MISSING チェックを通すためだけにダミー値を入れておくこと。
    ``heading_command`` は False 固定 (継承元の P 則を無効化する意思表示であり、
    かつ ``ranges.heading=None`` でも ``__init__`` のバリデーションを通すため)。
    """

    class_type: type = TargetHeadingCommand

    heading_command: bool = False

    turn_angle_range: tuple[float, float] = (0.3, math.pi)
    """1 コマンドあたりの回転量 |Δψ_0| [rad] のサンプル範囲。符号は別途ランダムに付く。
    ``turn_angle_curriculum`` がこの上限を段階的に拡げる。"""

    success_threshold: float = 0.087
    """「到達した」とみなす残り角 [rad] (既定 5°)。メトリクス集計と
    ``hold_after_settle_s`` の到達判定に使う。報酬には使わない。"""

    hold_after_settle_s: float = 0.0
    """初到達を検出してから、次の再サンプリングまで最低限確保する秒数。

    ``> 0`` のとき、目標圏内 (``success_threshold``) に初めて入った時点で
    ``time_left`` の下限をこの値に引き上げ、「回転終了後にその場で静止し続ける」
    状況を必ずこの秒数だけ作る。

    再サンプリング間隔 (``resampling_time_range``) を伸ばすだけでは、間隔が到達
    タイミングと無関係に引かれるため到達後の保持時間を保証できない (到達が遅いと
    残り時間が足りない)。0.0 で無効 (従来挙動)。
    """


##
# 歩行 ⇄ 回転の遷移学習用コマンド (2026-09-14)
##


MODE_WALK: int = 0
"""`TransitionCommand` のモード値: 歩行 expert が担当 (コマンド枠 = (vx, vy, ωz))。"""

MODE_TURN: int = 1
"""`TransitionCommand` のモード値: 回転 expert が担当 (コマンド枠 = [0, 0, Δψ/π])。"""

MODE_NAMES: dict[str, int] = {"walk": MODE_WALK, "turn": MODE_TURN}
"""CLI / cfg でモードを名前指定するための対応表。"""


class TransitionCommand(CommandTerm):
    """歩行コマンドと回転コマンドを per-env のモードで切り替える複合コマンド (遷移学習用)。

    歩行 expert (`K1FlatStancePlaneCfg` 系) と回転 expert (`K1FlatTurnCfg`) は観測レイアウトが
    同一 (1 ステップ 49 次元) で、``velocity_commands`` の 3 枠の「中身」だけが違う
    (歩行 = 速度指令 (vx, vy, ωz) / 回転 = 残り角 [0, 0, Δψ/π])。本コマンドは両方の
    生成器を内部に持ち、env ごとの ``mode`` に応じてどちらかの値を ``command`` として返す。
    観測・報酬・位相生成は従来どおり ``"base_velocity"`` を参照すればよく、モードに
    応じた中身が自動的に入る。

    モード遷移は RPG (Robust Policy Gating) の policy-transition randomization を
    コマンド追従設定に移植したもので、「実行途中で相手の expert に制御が渡る」状況を
    エピソード内に繰り返し作る::

        walk ──(walk_duration_range 経過)──▶ turn ──(到達 + turn_hold_range 保持
              ◀──(割り込み turn_interrupt_prob / turn_max_duration 超過)──┘  or 上記)──▶ walk

    * walk 区間: 歩行生成器の通常の再サンプリング (``resampling_time_range``・extreme
      corner・standing 抽選) はそのまま動く。区間長が尽きると turn へ。
    * turn 区間: 現在ヘディング基準で目標角を 1 つ発行し、到達 (``success_threshold``)
      後 ``turn_hold_range`` 秒だけ静止保持してから walk へ戻る。確率
      ``turn_interrupt_prob`` で到達前に割り込まれて walk へ戻る (上位からの中断を模擬)。
      ``turn_max_duration`` を超えても到達しなければ強制的に walk へ。
    * walk 復帰時は新しい歩行コマンドを引く (旋回後は新しい向きへ歩き出す想定)。

    **履歴バッファのコマンド枠のゼロ埋め**: 切替の瞬間に、観測履歴 (``policy`` /
    ``critic`` グループの ``velocity_commands`` 項の CircularBuffer) の全ステップを 0 に
    する。両 expert で履歴バッファを 1 本共有する (GPU メモリ都合) ため、切替前の
    「相手の意味のコマンド」が履歴に残るのを避け、「停止指令が続いていた」ように見せる。
    デプロイ側 (C++) も切替時に同じゼロ埋めを行うこと (学習と推論の契約)。

    ``mode`` (long, 0=walk / 1=turn) と ``switched`` (この step で切り替わった env) を公開
    しており、観測 ``transition_mode`` と ``MultiExpertPPO`` (どちらの expert がアクション
    を出すか) がこれを参照する。

    報酬側: 回転タスクの報酬は ``heading_error`` / ``origin_pos_w`` を本クラスの
    プロパティ経由で回転生成器から読む。歩行/回転専用の報酬は ``mode_gated`` で
    モードに応じてゼロ化すること (逆モード中は「誤った目標」を追うことになる)。

    NOTE: 継承元 ``CommandTerm`` の ``time_left`` / ``resampling_time_range`` は使わない
    (``compute`` を丸ごと差し替えている)。``reset`` → ``_resample`` → ``_resample_command``
    の経路だけ利用し、``_resample_command`` をエピソード開始時のモード初期化に充てる。
    """

    cfg: "TransitionCommandCfg"

    def __init__(self, cfg: "TransitionCommandCfg", env: "ManagerBasedEnv"):
        # 内部生成器。debug_vis は本クラス側で束ねるので強制 OFF にして生成する。
        # NOTE: CommandTerm.__init__ が set_debug_vis → _set_debug_vis_impl (委譲先を触る) を
        #       呼ぶので、super().__init__ より前に作っておく必要がある。
        walk_cfg = copy.deepcopy(cfg.walk_cfg)
        walk_cfg.debug_vis = False
        turn_cfg = copy.deepcopy(cfg.turn_cfg)
        turn_cfg.debug_vis = False
        self.walk = walk_cfg.class_type(walk_cfg, env)
        self.turn = turn_cfg.class_type(turn_cfg, env)

        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]

        n, dev = self.num_envs, self.device
        # --- モード状態 ---
        self.mode = torch.full((n,), MODE_WALK, dtype=torch.long, device=dev)
        self.switched = torch.zeros(n, dtype=torch.bool, device=dev)
        self._command_b = torch.zeros(n, 3, device=dev)
        # walk 区間の残り時間 / turn 区間の経過時間・到達・保持・割り込み
        self._walk_time_left = torch.zeros(n, device=dev)
        self._turn_elapsed = torch.zeros(n, device=dev)
        self._turn_settled = torch.zeros(n, dtype=torch.bool, device=dev)
        self._turn_hold_left = torch.zeros(n, device=dev)
        self._turn_interrupt_at = torch.full((n,), float("inf"), device=dev)

        # --- メトリクス (エピソード単位、reset で平均を取って 0 に戻す) ---
        # 内部生成器のメトリクスは逆モード中の値で汚れるので使わず、ここで
        # 「そのモードで動いていた step だけ」を集計する。
        for name in (
            "walk_error_vel_xy",
            "walk_error_vel_yaw",
            "turn_heading_error_deg",
            "turn_settle_time_s",
            "turn_success_rate",
            "turn_frac",
            "num_switches",
        ):
            self.metrics[name] = torch.zeros(n, device=dev)
        self._steps = torch.zeros(n, device=dev)
        self._walk_steps = torch.zeros(n, device=dev)
        self._walk_err_xy_sum = torch.zeros(n, device=dev)
        self._walk_err_yaw_sum = torch.zeros(n, device=dev)
        self._turn_steps = torch.zeros(n, device=dev)
        self._turn_err_sum = torch.zeros(n, device=dev)
        self._turn_issued = torch.zeros(n, device=dev)
        self._settle_sum = torch.zeros(n, device=dev)
        self._settle_cnt = torch.zeros(n, device=dev)
        self._num_switches = torch.zeros(n, device=dev)

    def __str__(self) -> str:
        msg = "TransitionCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tInitial turn prob: {self.cfg.initial_turn_prob}\n"
        msg += f"\tWalk duration range [s]: {self.cfg.walk_duration_range}\n"
        msg += f"\tTurn hold range [s]: {self.cfg.turn_hold_range}\n"
        msg += f"\tTurn interrupt prob / time [s]: {self.cfg.turn_interrupt_prob} / {self.cfg.turn_interrupt_time_range}\n"
        msg += f"\tTurn max duration [s]: {self.cfg.turn_max_duration}\n"
        msg += f"\tZero command history on switch: {self.cfg.zero_command_history_on_switch}\n"
        msg += "\t[walk] " + str(self.walk).replace("\n", "\n\t       ") + "\n"
        msg += "\t[turn] " + str(self.turn).replace("\n", "\n\t       ")
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """モードに応じた 3 次元コマンド。walk: (vx, vy, ωz) / turn: [0, 0, Δψ/π]。"""
        return self._command_b

    @property
    def is_turn(self) -> torch.Tensor:
        return self.mode == MODE_TURN

    @property
    def is_walk(self) -> torch.Tensor:
        return self.mode == MODE_WALK

    # --- 回転報酬 (track_heading_exp / heading_progress / base_xy_drift_l2 / ...) 向けの委譲 ---
    @property
    def heading_error(self) -> torch.Tensor:
        return self.turn.heading_error

    @property
    def origin_pos_w(self) -> torch.Tensor:
        return self.turn.origin_pos_w

    @property
    def heading_target(self) -> torch.Tensor:
        return self.turn.heading_target

    # --- 歩行側の互換属性 (play.py の viser 上書き等が触る) ---
    @property
    def vel_command_b(self) -> torch.Tensor:
        return self.walk.vel_command_b

    @property
    def is_standing_env(self) -> torch.Tensor:
        return self.walk.is_standing_env

    @property
    def is_heading_env(self) -> torch.Tensor:
        return self.walk.is_heading_env

    """
    Operations
    """

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = slice(None)
        # サンプルの無い env (そのモードを一度も走らなかった / 到達しなかった) を平均に
        # 含めると 0 で希釈されるので、サンプルのある env だけで平均を取り直す。
        masked: dict[str, float] = {}
        for name, s, c in (
            ("walk_error_vel_xy", self._walk_err_xy_sum, self._walk_steps),
            ("walk_error_vel_yaw", self._walk_err_yaw_sum, self._walk_steps),
            ("turn_heading_error_deg", self._turn_err_sum, self._turn_steps),
            ("turn_settle_time_s", self._settle_sum, self._settle_cnt),
            ("turn_success_rate", self._settle_cnt, self._turn_issued),
        ):
            cnt = c[env_ids]
            has = cnt > 0
            if has.any():
                val = (s[env_ids][has] / cnt[has]).mean().item()
                if name == "turn_heading_error_deg":
                    val *= 180.0 / math.pi
                masked[name] = val
        # super().reset() は metrics を平均して 0 に戻し、_resample → _resample_command
        # (エピソード初期化) を呼ぶ。累積バッファのクリアは _resample_command 側で行う
        # (平均を取る前に消してはいけない)。
        extras = super().reset(env_ids)
        for name in (
            "walk_error_vel_xy",
            "walk_error_vel_yaw",
            "turn_heading_error_deg",
            "turn_settle_time_s",
            "turn_success_rate",
        ):
            extras.pop(name, None)
        extras.update(masked)
        return extras

    def compute(self, dt: float):
        # 1) 直前 step のモードでメトリクスを積む
        self._update_metrics()
        self.switched[:] = False

        walk = self.is_walk
        turn = ~walk

        # 2) walk 区間: 区間タイマー + 歩行生成器自身の再サンプリング
        self._walk_time_left = torch.where(walk, self._walk_time_left - dt, self._walk_time_left)
        self.walk.time_left = torch.where(walk, self.walk.time_left - dt, self.walk.time_left)
        to_turn = walk & (self._walk_time_left <= 0.0)
        resample = walk & (self.walk.time_left <= 0.0) & ~to_turn
        if resample.any():
            self.walk._resample(resample.nonzero(as_tuple=False).flatten())

        # 3) turn 区間: 到達検出 → 保持 → 復帰 / 割り込み / タイムアウト
        self._turn_elapsed = torch.where(turn, self._turn_elapsed + dt, self._turn_elapsed)
        in_target = self.turn.heading_error.abs() < float(self.turn.cfg.success_threshold)
        newly_settled = turn & in_target & ~self._turn_settled
        if newly_settled.any():
            self._turn_settled |= newly_settled
            hold = torch.empty(int(newly_settled.sum().item()), device=self.device).uniform_(
                *self.cfg.turn_hold_range
            )
            self._turn_hold_left[newly_settled] = hold
            self._settle_sum += torch.where(newly_settled, self._turn_elapsed, torch.zeros_like(self._turn_elapsed))
            self._settle_cnt += newly_settled.float()
        holding = turn & self._turn_settled
        self._turn_hold_left = torch.where(holding, self._turn_hold_left - dt, self._turn_hold_left)
        to_walk = turn & (
            (self._turn_settled & (self._turn_hold_left <= 0.0))
            | (self._turn_elapsed >= self._turn_interrupt_at)
            | (self._turn_elapsed >= float(self.cfg.turn_max_duration))
        )

        # 4) 切替
        if to_turn.any():
            self._enter_turn(to_turn.nonzero(as_tuple=False).flatten(), count_switch=True)
        if to_walk.any():
            self._enter_walk(to_walk.nonzero(as_tuple=False).flatten(), count_switch=True)

        # 5) 内部生成器の毎 step 更新 (歩行: heading P 則 / standing ゼロ化、回転: Δψ 再計算)
        self.walk._update_command()
        self.turn._update_command()
        self._update_command()

        # 6) 切替 env の履歴バッファのコマンド枠をゼロ埋め
        if self.cfg.zero_command_history_on_switch and self.switched.any():
            self._zero_command_history(self.switched.nonzero(as_tuple=False).flatten())

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        walk = self.is_walk
        turn = ~walk
        err_xy = torch.norm(self.walk.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b[:, :2], dim=-1)
        err_yaw = torch.abs(self.walk.vel_command_b[:, 2] - self.robot.data.root_ang_vel_b[:, 2])
        zero = torch.zeros_like(err_xy)
        self._walk_err_xy_sum += torch.where(walk, err_xy, zero)
        self._walk_err_yaw_sum += torch.where(walk, err_yaw, zero)
        self._walk_steps += walk.float()
        self._turn_err_sum += torch.where(turn, self.turn.heading_error.abs(), zero)
        self._turn_steps += turn.float()
        self._steps += 1.0

        self.metrics["walk_error_vel_xy"] = self._walk_err_xy_sum / self._walk_steps.clamp(min=1.0)
        self.metrics["walk_error_vel_yaw"] = self._walk_err_yaw_sum / self._walk_steps.clamp(min=1.0)
        self.metrics["turn_heading_error_deg"] = (
            self._turn_err_sum / self._turn_steps.clamp(min=1.0) * (180.0 / math.pi)
        )
        self.metrics["turn_settle_time_s"] = self._settle_sum / self._settle_cnt.clamp(min=1.0)
        self.metrics["turn_success_rate"] = self._settle_cnt / self._turn_issued.clamp(min=1.0)
        self.metrics["turn_frac"] = self._turn_steps / self._steps.clamp(min=1.0)
        self.metrics["num_switches"] = self._num_switches

    def _resample_command(self, env_ids: Sequence[int]):
        """エピソード開始時の初期化 (``reset`` → ``_resample`` 経由でのみ呼ばれる)。"""
        ids = self._to_index_tensor(env_ids)
        if ids.numel() == 0:
            return
        # 累積メトリクスのクリア (super().reset() が平均を取った後に来る)
        for buf in (
            self._steps,
            self._walk_steps,
            self._walk_err_xy_sum,
            self._walk_err_yaw_sum,
            self._turn_steps,
            self._turn_err_sum,
            self._turn_issued,
            self._settle_sum,
            self._settle_cnt,
            self._num_switches,
        ):
            buf[ids] = 0.0
        # 内部生成器のエピソード初期化 (メトリクス零化 + コマンド再サンプル)。extras は捨てる。
        self.walk.reset(ids)
        self.turn.reset(ids)
        # 初期モード
        self._enter_walk(ids, count_switch=False, resample_walk=False)
        start_turn = torch.rand(ids.numel(), device=self.device) < float(self.cfg.initial_turn_prob)
        if start_turn.any():
            self._enter_turn(ids[start_turn], count_switch=False)
        # エピソード開始は「切替」ではない (履歴は ObservationManager 側でリセットされる)
        self.switched[ids] = False
        # 明示的な env.reset() は command_manager.compute() を挟まずに観測を計算するため、
        # ここで子生成器と複合コマンドを更新しておかないと初期観測のコマンド枠が古い値
        # (初回はゼロ) になり、履歴のバックフィルで最大 100 ステップ残る。
        self.walk._update_command()
        self.turn._update_command()
        self._update_command()

    def _update_command(self):
        self._command_b = torch.where(self.is_turn.unsqueeze(1), self.turn.command, self.walk.command)

    def _enter_turn(self, ids: torch.Tensor, count_switch: bool):
        """指定 env を turn モードにし、現在ヘディング基準の目標角を 1 つ発行する。"""
        self.mode[ids] = MODE_TURN
        # 目標角・基準位置・到達計測のリセットは回転生成器のロジックをそのまま使う
        self.turn._resample_command(ids)
        self.turn.command_counter[ids] += 1
        self._turn_elapsed[ids] = 0.0
        self._turn_settled[ids] = False
        self._turn_hold_left[ids] = 0.0
        m = ids.numel()
        interrupt = torch.rand(m, device=self.device) < float(self.cfg.turn_interrupt_prob)
        t_int = torch.empty(m, device=self.device).uniform_(*self.cfg.turn_interrupt_time_range)
        self._turn_interrupt_at[ids] = torch.where(interrupt, t_int, torch.full_like(t_int, float("inf")))
        self._turn_issued[ids] += 1.0
        if count_switch:
            self.switched[ids] = True
            self.command_counter[ids] += 1
            self._num_switches[ids] += 1.0

    def _enter_walk(self, ids: torch.Tensor, count_switch: bool, resample_walk: bool = True):
        """指定 env を walk モードにし、新しい歩行コマンドと区間長を引く。"""
        self.mode[ids] = MODE_WALK
        if resample_walk:
            # 歩行生成器の通常の再サンプル (time_left も引き直す。extreme / standing 抽選込み)
            self.walk._resample(ids)
        self._walk_time_left[ids] = torch.empty(ids.numel(), device=self.device).uniform_(
            *self.cfg.walk_duration_range
        )
        if count_switch:
            self.switched[ids] = True
            self.command_counter[ids] += 1
            self._num_switches[ids] += 1.0

    def _zero_command_history(self, ids: torch.Tensor):
        """観測履歴バッファ内のコマンド枠 (全ステップ) を 0 にする。

        ``CircularBuffer.reset()`` は使わない: それは次の append で全スロットを新しい値で
        バックフィルする (= 「ずっと新コマンドだった」ように見える) ため。ここでは
        ``_buffer`` を直接 0 にして「切替前は停止指令だった」形にする。
        """
        obs_manager = getattr(self._env, "observation_manager", None)
        if obs_manager is None:
            return
        buffers = getattr(obs_manager, "_group_obs_term_history_buffer", None)
        if not buffers:
            return
        for group in self.cfg.history_groups:
            circular = buffers.get(group, {}).get(self.cfg.history_term)
            if circular is not None and circular._buffer is not None:
                circular._buffer[:, ids] = 0.0

    def _to_index_tensor(self, env_ids: Sequence[int] | slice | torch.Tensor) -> torch.Tensor:
        if isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device)[env_ids]
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long).flatten()

    """
    可視化: 内部生成器の両方に委譲する (歩行: 指令/実速度の矢印、回転: 目標/現在ヘディング)。
    """

    def _set_debug_vis_impl(self, debug_vis: bool):
        self.walk._set_debug_vis_impl(debug_vis)
        self.turn._set_debug_vis_impl(debug_vis)

    def _debug_vis_callback(self, event):
        self.walk._debug_vis_callback(event)
        self.turn._debug_vis_callback(event)


@configclass
class TransitionCommandCfg(CommandTermCfg):
    """`TransitionCommand` の設定クラス。

    ``resampling_time_range`` は継承元の必須項目だが本コマンドでは使わない (モード遷移
    ロジックが時間管理を行う)。巨大なダミー値を既定にしてある。
    """

    class_type: type = TransitionCommand

    resampling_time_range: tuple[float, float] = (1.0e6, 1.0e6)

    asset_name: str = "robot"

    walk_cfg: UniformVelocityCommandCfg = MISSING
    """歩行コマンド生成器の cfg (通常 ``ExtremeVelocityCommandCfg``)。debug_vis は無視される。"""

    turn_cfg: "TargetHeadingCommandCfg" = MISSING
    """回転コマンド生成器の cfg。``success_threshold`` を到達判定に使う。
    ``resampling_time_range`` / ``hold_after_settle_s`` は本コマンドのモード遷移が代替するので無視される。"""

    initial_turn_prob: float = 0.3
    """エピソード開始時に turn モードから始める確率。"""

    walk_duration_range: tuple[float, float] = (2.0, 6.0)
    """walk 区間の長さ [s]。尽きると turn へ切り替わる。"""

    turn_hold_range: tuple[float, float] = (0.2, 1.0)
    """turn で目標に到達してから walk へ戻すまでの静止保持時間 [s]。"""

    turn_interrupt_prob: float = 0.15
    """turn 区間が到達前に割り込まれて walk へ戻る確率 (上位からの中断を模擬)。"""

    turn_interrupt_time_range: tuple[float, float] = (0.15, 0.8)
    """割り込みが起きる場合の、turn 開始からの時刻 [s]。"""

    turn_max_duration: float = 4.0
    """turn 区間の上限 [s]。到達できなくてもこれを超えたら walk へ戻す。"""

    zero_command_history_on_switch: bool = True
    """切替時に観測履歴バッファのコマンド枠を 0 にするか (デプロイ側の契約と一致させる)。"""

    history_groups: tuple[str, ...] = ("policy", "critic")
    """ゼロ埋め対象の観測グループ名。"""

    history_term: str = "velocity_commands"
    """ゼロ埋め対象の観測項名。"""


# ---------------------------------------------------------------------------
# ドリブル (Isaac-Velocity-Flat-K1-Dribble-Target-v0) 用の目標点コマンド
# ---------------------------------------------------------------------------

_PATH_SHAPES = ("straight", "curve", "l_shape", "z_shape", "oval", "s_curve", "v_turn", "u_turn", "figure8")
# ローカル座標 (始点 = ボール、x = 進行方向、y = 左) で作る形。shape_params で大きさの範囲を指定する。
_LOCAL_SHAPES = ("oval", "s_curve", "v_turn", "u_turn", "figure8")
_MAX_WAYPOINTS = 32


def _u(n: int, rng, device) -> torch.Tensor:
    """(lo, hi) の一様乱数 (n, 1)。"""
    lo, hi = rng
    return torch.empty(n, 1, device=device).uniform_(float(lo), float(hi))


def _local_path(shape: str, params: dict, n: int, device) -> torch.Tensor:
    """ローカル座標のウェイポイント列 (n, K, 2) を返す (始点 (0, 0) は含まない、最後が最終目標)。

    すべて「左に曲がる」向きで作り、呼び出し側で y を確率 0.5 で反転する。

    * oval     (O 字): 始点で +x に接する楕円を 1 周して始点に戻る。半軸 a (進行方向)・b (横)。K = n_points
    * s_curve  (S 字スラローム): y = A sin(2π x / λ)、x ∈ (0, periods·λ]。K = n_points
    * v_turn   (V 字の鋭角ターン): +x に leg1 進み、turn_deg (120〜150°) 左に向きを変えて leg2 進む。K = 2
    * u_turn   (U ターン): +x に leg1 進み、横に width 移り、-x に leg2 戻る。K = 3
    * figure8  (8 の字): 半径 R の円を 2 つ、始点 (交点) から左回り → 右回りで 1 周ずつ。K = 2 × n_points_per_loop
    """
    if shape == "oval":
        a, b = _u(n, params["a"], device), _u(n, params["b"], device)
        k = int(params.get("n_points", 16))
        t = -math.pi / 2 + 2 * math.pi * torch.arange(1, k + 1, device=device).float() / k  # (k,)
        return torch.stack([a * torch.cos(t), b + b * torch.sin(t)], dim=2)
    if shape == "s_curve":
        amp, lam, per = _u(n, params["amplitude"], device), _u(n, params["wavelength"], device), _u(n, params["periods"], device)
        k = int(params.get("n_points", 12))
        x = per * lam * torch.arange(1, k + 1, device=device).float() / k  # (n, k)
        return torch.stack([x, amp * torch.sin(2 * math.pi * x / lam)], dim=2)
    if shape == "v_turn":
        l1, l2 = _u(n, params["leg1"], device), _u(n, params["leg2"], device)
        phi = torch.deg2rad(_u(n, params["turn_deg"], device))
        corner = torch.cat([l1, torch.zeros_like(l1)], dim=1)
        goal = corner + l2 * torch.cat([torch.cos(phi), torch.sin(phi)], dim=1)
        return torch.stack([corner, goal], dim=1)
    if shape == "u_turn":
        l1, l2, w = _u(n, params["leg1"], device), _u(n, params["leg2"], device), _u(n, params["width"], device)
        c1 = torch.cat([l1, torch.zeros_like(l1)], dim=1)
        c2 = torch.cat([l1, w], dim=1)
        goal = torch.cat([l1 - l2, w], dim=1)
        return torch.stack([c1, c2, goal], dim=1)
    if shape == "figure8":
        r = _u(n, params["radius"], device)
        k = int(params.get("n_points_per_loop", 12))
        t = 2 * math.pi * torch.arange(1, k + 1, device=device).float() / k  # (k,)
        loop1 = torch.stack([r * torch.sin(t), r - r * torch.cos(t)], dim=2)  # 左回り、中心 (0, R)
        loop2 = torch.stack([r * torch.sin(t), -(r - r * torch.cos(t))], dim=2)  # 右回り、中心 (0, -R)
        return torch.cat([loop1, loop2], dim=1)
    raise ValueError(shape)


_LEGACY_SHAPES = ("straight", "curve", "l_shape", "z_shape")


def _legacy_path(shape: str, stage: dict, n: int, sign: torch.Tensor, cfg, device) -> tuple[torch.Tensor, torch.Tensor]:
    """従来の形 (straight / curve / l_shape / z_shape) を、始点 (0, 0) からの相対位置 (ワールド軸) で作る。

    目標 G = (pos_x, pos_y)。omni_prob の割合で方位を一様に回し、far_prob の割合で距離を伸ばす
    (2026-10-18 からの作り方そのまま)。戻り値は (点 (n, K, 2), 点の数 (n,))。
    """
    offset = torch.cat([_u(n, stage.get("pos_x", (1.0, 1.0)), device), _u(n, stage.get("pos_y", (0.0, 0.0)), device)], 1)
    dist = torch.norm(offset, dim=1, keepdim=True).clamp(min=1e-6)
    mode = torch.rand(n, 1, device=device)
    bearing = torch.empty(n, 1, device=device).uniform_(-math.pi, math.pi)
    omni_offset = dist * torch.cat([torch.cos(bearing), torch.sin(bearing)], 1)
    px, py = stage.get("pos_x", (1.0, 1.0)), stage.get("pos_y", (0.0, 0.0))
    max_dist = math.hypot(max(abs(v) for v in px), max(abs(v) for v in py))
    far_offset = offset / dist * torch.empty(n, 1, device=device).uniform_(max_dist, max_dist * cfg.far_scale)
    omni = mode < cfg.omni_prob
    far = (mode >= cfg.omni_prob) & (mode < cfg.omni_prob + cfg.far_prob)
    goal = torch.where(omni, omni_offset, torch.where(far, far_offset, offset))
    length = torch.norm(goal, dim=1, keepdim=True).clamp(min=1e-6)
    normal = torch.cat([-goal[:, 1:2], goal[:, 0:1]], 1) / length
    if shape == "straight":
        pts = [goal]
    elif shape == "curve":
        pts = [0.5 * goal + sign * cfg.curve_offset_frac * length * normal, goal]
    elif shape == "l_shape":
        pts = [torch.cat([goal[:, 0:1], torch.zeros_like(goal[:, 1:2])], 1), goal]
    else:  # z_shape
        amp = sign * cfg.z_amplitude
        pts = [goal / 3.0 + amp * normal, 2.0 * goal / 3.0 - amp * normal, goal]
    return torch.stack(pts, 1), torch.full((n,), len(pts), dtype=torch.long, device=device)


def random_polyline(n: int, target_length: torch.Tensor, device, min_seg: float = 0.5, max_seg: float = 3.0,
                    min_points: int = 2, max_points: int = 5, max_turn_deg: float = 90.0) -> tuple[torch.Tensor, torch.Tensor]:
    """経路計画 (障害物を迂回する経路) に近い「ランダムな折れ線」をローカル座標で作る。

    始点 (0, 0) から +x 向きに出発し、点の数 k ∈ [min_points, max_points] (始点を含まない)、
    各区間の長さ ∈ [min_seg, max_seg]、各点での曲がり ∈ [0, max_turn_deg]° (左右ランダム)。
    合計の長さが target_length (n,) になるよう、k は「その長さを作れる範囲」から一様に選び、
    区間の長さは一様乱数を合計が target_length になるよう比例配分してから [min_seg, max_seg] に収める
    (target_length が max_points × max_seg を超えるときは、その上限の長さになる)。
    戻り値は (点 (n, max_points, 2)、余りは最後の点で埋める, 点の数 (n,))。
    """
    L = target_length.clamp(min=min_seg * min_points)
    k_lo = torch.clamp(torch.ceil(L / max_seg), min=min_points, max=max_points)
    k_hi = torch.clamp(torch.floor(L / min_seg), min=min_points, max=max_points)
    k_hi = torch.maximum(k_hi, k_lo)
    k = (k_lo + torch.floor(torch.rand(n, device=device) * (k_hi - k_lo + 1))).clamp(max=k_hi).long()  # (n,)
    idx = torch.arange(max_points, device=device).unsqueeze(0)  # (1, P)
    active = idx < k.unsqueeze(1)  # (n, P)
    raw = torch.empty(n, max_points, device=device).uniform_(min_seg, max_seg) * active
    seg = (raw * (L / raw.sum(dim=1).clamp(min=1e-6)).unsqueeze(1)).clamp(min_seg, max_seg) * active
    turn = torch.deg2rad(torch.empty(n, max_points, device=device).uniform_(0.0, max_turn_deg))
    turn = turn * torch.where(torch.rand(n, max_points, device=device) < 0.5, -1.0, 1.0)
    turn[:, 0] = 0.0  # 最初の区間は +x 向き (曲がりは 2 点目以降)
    heading = torch.cumsum(turn, dim=1)
    step = torch.stack([seg * torch.cos(heading), seg * torch.sin(heading)], dim=2)
    pts = torch.cumsum(step, dim=1)  # 非アクティブな区間は長さ 0 なので最後の点のまま
    return pts, k


def planner_legs(n: int, device, max_legs: int, leg_length: tuple[float, float], obstacle_radius: float,
                 vertex_probs: tuple[float, float, float], junction_turn_deg: float) -> torch.Tensor:
    """経路計画に近い折れ線 (2026-12-06) の材料: 区間 (leg) を max_legs 本つないだ点列 (n, max_legs × 3, 2) を返す。

    実機の経路計画は「ボール → ゴール」の直線か、障害物 (半径 obstacle_radius の円) を避ける 1〜2 個の頂点の折れ線を出す。
    1 本の leg = 長さ U(leg_length) の直線で、頂点の数は vertex_probs (0 / 1 / 2 個) で選ぶ。
    障害物の中心は leg の U(0.3, 0.7) の位置、頂点はそこから横 (左右ランダム) に obstacle_radius。2 個のときは
    前後に ±0.5 m ずらした 2 点。leg のつなぎ目 (= その時点のゴール) で向きを U(±junction_turn_deg) 変える。
    1 本の leg は 3 点 (頂点の数が少ないときは終点を繰り返す) なので、点の数は leg の数 × 3。
    """
    k = max_legs
    D = torch.empty(n, k, device=device).uniform_(*leg_length)
    pr = torch.tensor(vertex_probs, device=device, dtype=torch.float)
    nv = torch.multinomial(pr / pr.sum(), n * k, replacement=True).view(n, k)
    f = torch.empty(n, k, device=device).uniform_(0.3, 0.7)
    side = torch.where(torch.rand(n, k, device=device) < 0.5, -1.0, 1.0) * obstacle_radius
    c = f * D
    zero = torch.zeros_like(D)
    end = torch.stack([D, zero], -1)
    p1 = torch.where((nv == 0).unsqueeze(-1), end, torch.stack([torch.where(nv == 2, c - 0.5, c), side], -1))
    p2 = torch.where((nv == 2).unsqueeze(-1), torch.stack([c + 0.5, side], -1), end)
    local = torch.stack([p1, p2, end], 2)  # (n, k, 3, 2)
    turn = torch.deg2rad(torch.empty(n, k, device=device).uniform_(-junction_turn_deg, junction_turn_deg))
    turn[:, 0] = 0.0
    head = torch.cumsum(turn, 1)
    ch, sh = torch.cos(head).unsqueeze(-1), torch.sin(head).unsqueeze(-1)
    world = torch.stack([ch * local[..., 0] - sh * local[..., 1], sh * local[..., 0] + ch * local[..., 1]], -1)
    leg_end = world[:, :, 2]  # (n, k, 2)
    origin = torch.cat([torch.zeros_like(leg_end[:, :1]), torch.cumsum(leg_end, 1)[:, :-1]], 1)
    return (world + origin.unsqueeze(2)).reshape(n, k * 3, 2)


def truncate_legs(points: torch.Tensor, target_length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """planner_legs の点列を、長さが target_length (n,) に一番近い leg の終わりで切る。
    戻り値は (点 (n, P, 2)、余りは最後の点で埋める, 点の数 (n,))。"""
    n, p = points.shape[:2]
    full = torch.cat([torch.zeros_like(points[:, :1]), points], 1)
    cum = torch.cumsum(torch.norm(full[:, 1:] - full[:, :-1], dim=2), 1)  # (n, P) 各点までの長さ
    leg_cum = cum[:, 2::3]  # 各 leg の終わりまでの長さ
    legs = (leg_cum - target_length.unsqueeze(1)).abs().argmin(1) + 1
    cnt = legs * 3
    last = points[torch.arange(n, device=points.device), cnt - 1]
    keep = torch.arange(p, device=points.device).unsqueeze(0) < cnt.unsqueeze(1)
    return torch.where(keep.unsqueeze(2), points, last.unsqueeze(1)), cnt


def vertex_indices_mask(points: torch.Tensor, count: torch.Tensor, spacing: float, max_points: int) -> torch.Tensor:
    """始点を含まない折れ線 (n, P, 2) の各点 (頂点と終点) が、densify_polyline の点列で何番目かの印 (n, max_points)。"""
    n = len(points)
    full = torch.cat([torch.zeros_like(points[:, :1]), points], 1)
    cum = torch.cumsum(torch.norm(full[:, 1:] - full[:, :-1], dim=2), 1)
    idx = torch.round(cum / spacing).long().clamp(max=max_points - 1)
    valid = torch.arange(points.shape[1], device=points.device).unsqueeze(0) < count.unsqueeze(1)
    mask = torch.zeros(n, max_points, dtype=torch.bool, device=points.device)
    rows = torch.arange(n, device=points.device).unsqueeze(1).expand_as(idx)
    mask[rows[valid], idx[valid]] = True
    return mask


def path_length(points: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """始点 (0, 0) からの折れ線 (n, K, 2) の長さ (n,)。count 個目以降は無視する。"""
    full = torch.cat([torch.zeros_like(points[:, :1]), points], 1)
    seg = torch.norm(full[:, 1:] - full[:, :-1], dim=2)
    mask = torch.arange(points.shape[1], device=points.device).unsqueeze(0) < count.unsqueeze(1)
    return (seg * mask).sum(1)


def waypoint_passed(
    ball_xy: torch.Tensor, wp_xy: torch.Tensor, prev_xy: torch.Tensor, radius: float, max_cross_distance: float | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """ウェイポイントの通過判定 (実機の推論ノードも同じ式を使う)。

    W = 今のウェイポイント、P = 1 つ前の点 (最初のウェイポイントでは経路の始点)、B = ボール中心 (xy)、
    u = (W - P) / |W - P| (入ってきた区間の向き) として、次のどちらかで通過:

    * 到達:   |B - W| < radius
    * 越えた: (B - W)・u >= 0   (W を通り、入ってきた区間に垂直な直線を、進行方向に越えた)

    二等分線ではなく「入ってきた区間に垂直な線」を使うので、V 字・U ターンでも角 W まで行かないと通過しない。
    max_cross_distance を指定すると、「越えた」は |B - W| < max_cross_distance のときだけ数える
    (O 字・8 の字でループの内側を突っ切って、離れたウェイポイントの線を次々に越えるのを防ぐ)。
    戻り値は (到達で通過, 越えて通過) の bool (n,)。
    """
    d = ball_xy - wp_xy
    reached = torch.norm(d, dim=1) < radius
    seg = wp_xy - prev_xy
    u = seg / torch.norm(seg, dim=1, keepdim=True).clamp(min=1e-6)
    crossed = (d * u).sum(dim=1) >= 0.0
    if max_cross_distance is not None:
        crossed = crossed & (torch.norm(d, dim=1) < max_cross_distance)
    return reached, crossed


# ---------------------------------------------------------------------------
# 2026-11-04: 曲率と参照速度の方式 (dense_path)。経路を等間隔の点列にし、ボールから経路に沿って lookahead 先の点を
# 目標にする (Pure Pursuit)。参照速度は経路の曲率から決める (mdp/trajectory_generator.py と同じ式)。
# ---------------------------------------------------------------------------


def densify_polyline(points: torch.Tensor, count: torch.Tensor, spacing: float, max_points: int) -> tuple[torch.Tensor, torch.Tensor]:
    """始点を含む折れ線 (n, K, 2、count 個目以降は最後の点の繰り返し) を、弧長 spacing ごとの点列にする。

    戻り値は (点 (n, max_points, 2), 点の数 (n,))。最後の点は折れ線の終点。点の数より後ろは終点で埋める。
    """
    seg = points[:, 1:] - points[:, :-1]
    length = torch.norm(seg, dim=2) * (torch.arange(seg.shape[1], device=points.device).unsqueeze(0) < (count - 1).unsqueeze(1))
    cum = torch.cat([torch.zeros_like(length[:, :1]), torch.cumsum(length, 1)], 1)  # (n, K)
    total = cum[:, -1:]
    s = (torch.arange(max_points, device=points.device, dtype=points.dtype) * spacing).unsqueeze(0).expand(len(points), -1)
    s = torch.minimum(s, total)
    idx = (torch.searchsorted(cum.contiguous(), s.contiguous(), right=True) - 1).clamp(0, seg.shape[1] - 1)
    frac = (s - torch.gather(cum, 1, idx)) / torch.gather(length, 1, idx).clamp(min=1e-6)
    base = torch.gather(points, 1, idx.unsqueeze(2).expand(-1, -1, 2))
    step = torch.gather(seg, 1, idx.unsqueeze(2).expand(-1, -1, 2))
    out = base + frac.clamp(0.0, 1.0).unsqueeze(2) * step
    n_pts = (torch.ceil(total.squeeze(1) / spacing - 1e-6).long() + 1).clamp(2, max_points)
    end = torch.gather(points, 1, (count - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, 2))
    tail = torch.arange(max_points, device=points.device).unsqueeze(0) >= (n_pts - 1).unsqueeze(1)
    return torch.where(tail.unsqueeze(2), end, out), n_pts


def limit_accel_torch(v_cap: torch.Tensor, ds: float, a_acc: float, a_dec: float) -> torch.Tensor:
    """trajectory_generator.limit_accel の torch 版 ((n, M)、最後の軸が弧長)。"""
    w = v_cap.double() ** 2
    i = torch.arange(w.shape[1], device=w.device, dtype=w.dtype).unsqueeze(0)
    w = torch.minimum(w, 2 * a_acc * ds * i + torch.cummin(w - 2 * a_acc * ds * i, dim=1).values)
    r = w.flip(1)
    r = torch.minimum(r, 2 * a_dec * ds * i + torch.cummin(r - 2 * a_dec * ds * i, dim=1).values)
    return torch.sqrt(r.flip(1).clamp(min=0.0)).to(v_cap.dtype)


def path_speed_profile(
    points: torch.Tensor, n_pts: torch.Tensor, spacing: float, params: dict, hold: torch.Tensor | None = None,
    v_start: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """等間隔の点列 (n, M, 2) の参照速度 (n, M) と、終点までの時間 (n,) を返す。

    trajectory_generator と同じ式: 前方 lookahead_m の最大 |κ| から v = min(v_max, sqrt(a_lat_max / |κ|))、
    始点と終点で 0、加速度 a_acc・減速度 a_dec の台形。曲率は点ごとの向きの変化 ÷ spacing (折れ線の角では大きくなる)。
    params の v_max / a_lat_max / a_acc / a_dec は数か、env ごとの値 (n,) のテンソル (速さのカリキュラム、2026-11-28)。
    hold (n, M) を渡すと、停止点 (hold > 0) で速度 0 にし、時間に停止の長さを足す (trajectory_generator と同じ)。
    v_start (n,) を渡すと、始点の速度を 0 ではなく min(曲率の上限, v_start) にする (経路の作り直し、2026-12-06:
    作り直した経路の始点は「前の参照速度」で走っている途中なので、推論ノードと同じく v² = 前の v_ref² から始める)。
    """
    n, m = points.shape[:2]

    def col(x):
        return x.view(-1, 1) if torch.is_tensor(x) else x

    d = points[:, 1:] - points[:, :-1]
    head = torch.atan2(d[..., 1], d[..., 0])
    dth = torch.atan2(torch.sin(head[:, 1:] - head[:, :-1]), torch.cos(head[:, 1:] - head[:, :-1]))
    idx = torch.arange(m, device=points.device).unsqueeze(0)
    kappa = torch.zeros(n, m, device=points.device)
    kappa[:, 1:-1] = dth.abs() / spacing
    kappa = kappa * (idx < (n_pts - 1).unsqueeze(1))
    w = max(int(round(params["lookahead_m"] / spacing)), 1)
    look = torch.nn.functional.pad(kappa, (0, w)).unfold(1, w + 1, 1).max(dim=2).values
    v_max = col(params["v_max"])
    v = torch.sqrt(col(params["a_lat_max"]) / look.clamp(min=1e-6))
    v = torch.minimum(v, v_max) if torch.is_tensor(v_max) else v.clamp(max=v_max)
    zero = (idx >= (n_pts - 1).unsqueeze(1))
    if v_start is None:
        zero = zero | (idx == 0)
    else:
        v = torch.where(idx == 0, torch.minimum(v, v_start.view(-1, 1).to(v.dtype)), v)
    if hold is not None:
        zero = zero | (hold > 0.0)
    v = torch.where(zero, torch.zeros_like(v), v)
    v = limit_accel_torch(v, spacing, col(params["a_acc"]), col(params["a_dec"]))
    vm = (0.5 * (v[:, 1:] + v[:, :-1])).clamp(min=1e-3)
    seg_t = spacing / vm * (idx[:, 1:] < n_pts.unsqueeze(1))
    t = seg_t.sum(1)
    if hold is not None:
        t = t + hold.sum(1)
    return v, t


class WaypointPose2dCommand(CommandTerm):
    """ボールをウェイポイント列に沿って運ばせるコマンド (ワールド座標の点列)。

    実機では戦略の経路計画 (pathplan_lib) が、ボールを始点に障害物を避けるウェイポイント列を出し、推論ノードが
    今のウェイポイントを target_pos_rel として入れる。学習ではその点列をコースの形から作る。

    **レベル (env ごと)**: dribble_target_range_curriculum が env ごとのレベル (:attr:`env_level`) を決め、
    :attr:`stages` (レベルの設定の一覧) を渡す。経路は env のレベルの形で作る。カリキュラムが無いとき
    (再生など) は cfg の path_shape / ranges / shape_params の 1 レベルとして扱う。

    **経路の作り方**: 始点 S = ボールの現在位置。進行方向は通常ワールド +x (リセット直後のロボットの向き)、
    omni_prob の割合で全方位。左右はランダムに反転。

    * 従来の形 (straight / curve / l_shape / z_shape): 目標のオフセット (pos_x, pos_y) から (_legacy_path)
    * ローカル座標で作る形 (oval / s_curve / v_turn / u_turn / figure8): shape_params の範囲から (_local_path)
    * random_polyline_prob の割合で、同じレベルのコースの長さを持つ「ランダムな折れ線」(random_polyline) に置き換える

    **通過判定**: :func:`waypoint_passed` (到達 0.3m、または入ってきた区間に垂直な線を越えた)。最終ウェイポイントでは
    進まない (成功判定は terminations.ball_reached_target)。

    **経路の引き直し**: :meth:`replan` (events.replan_dribble_path から呼ばれる) が、実機と同じく「今のボール位置を始点、
    未通過の点を先頭」の新しい列にして、途中のウェイポイントを横にずらす。最終目標は動かさない。

    **制限時間**: エピソードの経路の長さ L から max(time_limit_min_s, L / time_limit_speed + time_limit_margin_s)
    (上限 time_limit_max_s)。terminations.dribble_time_out が使う。

    観測・報酬は :attr:`pos_command_w` (= 今のウェイポイント) だけを見る。
    """

    cfg: WaypointPose2dCommandCfg

    def __init__(self, cfg: WaypointPose2dCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        n, dev = self.num_envs, self.device
        self.start_w = torch.zeros(n, 2, device=dev)
        self.waypoints_w = torch.zeros(n, _MAX_WAYPOINTS, 3, device=dev)
        self.num_waypoints = torch.ones(n, dtype=torch.long, device=dev)
        self.waypoint_index = torch.zeros(n, dtype=torch.long, device=dev)
        self.pos_command_b = torch.zeros(n, 2, device=dev)
        # env ごとのレベル (0 始まり) とエピソードの種類。カリキュラムが書き換える。
        self.stages: list[dict] | None = None
        self.env_level = torch.zeros(n, dtype=torch.long, device=dev)
        self.env_mixed = torch.zeros(n, dtype=torch.bool, device=dev)  # 前のレベルの混合で選ばれた
        self.env_polyline = torch.zeros(n, dtype=torch.bool, device=dev)  # ランダムな折れ線
        # ログ・解析用: 最後にウェイポイントを進めた / 経路を引き直したときの common_step_counter
        self.last_advance_step = torch.full((n,), -(10**9), dtype=torch.long, device=dev)
        self.last_replan_step = torch.full((n,), -(10**9), dtype=torch.long, device=dev)
        self.pass_count = {"reached": 0, "crossed": 0}
        # エピソードの経路の長さと制限時間 (dribble_time_out が使う)
        self.path_length_m = torch.zeros(n, device=dev)
        self.time_limit_s = torch.full((n,), float(cfg.time_limit_min_s), device=dev)
        self.metrics["ball_target_distance"] = torch.zeros(n, device=dev)
        self.metrics["waypoint_index"] = torch.zeros(n, device=dev)
        # 2026-11-04: 曲率と参照速度の方式 (cfg.dense_path)。経路は spacing ごとの点列 path_w、参照速度 path_v、
        # 停止時間 path_hold。progress = ボールに一番近い点 (前向きにだけ進む)、carrot = 目標の点 (progress + lookahead、
        # 未解除の停止点より先には行かない)。目標の点は waypoints_w[:, 0] に入れ、pos_command_w はそれを返す。
        self.env_generated = torch.zeros(n, dtype=torch.bool, device=dev)  # 生成した軌道 (プール) のエピソード
        self.env_speed_stage = torch.zeros(n, dtype=torch.long, device=dev)  # 速さのカリキュラムの段 (cfg.speed_stages)
        self.env_speed_mixed = torch.zeros(n, dtype=torch.bool, device=dev)  # 下の段から選んだ (進級の判定に数えない)
        if cfg.dense_path:
            m = cfg.dense_max_points
            self.path_w = torch.zeros(n, m, 2, device=dev)
            self.path_v = torch.zeros(n, m, device=dev)
            self.path_hold = torch.zeros(n, m, device=dev)
            self.path_n = torch.full((n,), 2, dtype=torch.long, device=dev)
            self.progress = torch.zeros(n, dtype=torch.long, device=dev)
            self.carrot = torch.zeros(n, dtype=torch.long, device=dev)
            self.stop_idx = torch.full((n,), m, dtype=torch.long, device=dev)  # 次の未解除の停止点 (無ければ m)
            self.stop_timer = torch.zeros(n, device=dev)
            self.v_ref = torch.zeros(n, device=dev)  # 観測: 目標の点の参照速度
            self.v_ref_ball = torch.zeros(n, device=dev)  # 報酬: ボールの位置の参照速度
            self.path_tangent = torch.zeros(n, 2, device=dev)  # 報酬: ボールの位置の経路の向き
            self.speed_params = self._speed_params()
            # 軌道に戻る動作 (cfg.recover_enter_m)。path_dist = ボールと経路の距離、ball_vel_dir = ボールの速度の目標の向き
            self.path_dist = torch.zeros(n, device=dev)
            self.recovering = torch.zeros(n, dtype=torch.bool, device=dev)
            self.recover_timer = torch.zeros(n, device=dev)
            self.ball_vel_dir = torch.zeros(n, 2, device=dev)
            # 経路の作り直し (cfg.replan_dist_m、2026-12-06)。vertex_mask = 折れ線の頂点と終点の点列の番号の印、
            # env_planner = 経路計画に近い折れ線のエピソード、replanned = このステップの更新で作り直した
            # (次のステップの報酬で、経路に沿ったポテンシャル形式の報酬を 0 にする。env._dribble_replanned で渡す)
            self.vertex_mask = torch.zeros(n, m, dtype=torch.bool, device=dev)
            self.env_planner = torch.zeros(n, dtype=torch.bool, device=dev)
            self.replan_timer = torch.full((n,), 1e9, device=dev)
            self.replan_count = torch.zeros(n, device=dev)
            self.replanned = torch.zeros(n, dtype=torch.bool, device=dev)
            env.__dict__["_dribble_replanned"] = self.replanned
            self.pool = None
            self.pools = None  # レベルごとのプール (cfg.generator_levels)
            if cfg.generated_path_prob > 0.0:
                from .trajectory_generator import TrajectoryGeneratorCfg, generate_pool

                cache = os.path.expanduser(cfg.generator_pool_cache_dir) if cfg.generator_pool_cache_dir else None
                # プールは CPU に置き、リセットで選んだ分だけ GPU に送る (12GB の GPU では GPU に置くと学習の更新で足りなくなった)
                def _gcfg(over: dict):
                    g = TrajectoryGeneratorCfg(**{**cfg.generator_params, **over, "waypoint_spacing": cfg.dense_spacing})
                    if cfg.generator_no_stops:
                        g.segment_probs = (*tuple(g.segment_probs)[:3], 0.0)
                    return g

                if cfg.generator_levels:
                    self.pools = []
                    for i, lv in enumerate(cfg.generator_levels):
                        gcfg = _gcfg(lv)
                        pool = generate_pool(gcfg, cfg.generator_pool_size_per_level, m, seed=cfg.generator_pool_seed + i, cache_dir=cache)
                        self.pools.append({k: torch.as_tensor(v) for k, v in pool.items()})
                else:
                    gcfg = _gcfg({})
                    pool = generate_pool(gcfg, cfg.generator_pool_size, m, seed=cfg.generator_pool_seed, cache_dir=cache)
                    self.pool = {k: torch.as_tensor(v) for k, v in pool.items()}
            # 地面の端 (x, y の絶対値の上限 [m])。terrain_generator の地面は原点を中心に置かれる
            self.terrain_half = None
            terrain = getattr(env.scene, "terrain", None)
            tg = terrain.cfg.terrain_generator if terrain is not None else None
            if tg is not None and cfg.generated_bounds_margin_m is not None:
                self.terrain_half = (tg.size[0] * tg.num_rows / 2 + tg.border_width - cfg.generated_bounds_margin_m,
                                     tg.size[1] * tg.num_cols / 2 + tg.border_width - cfg.generated_bounds_margin_m)
            self.metrics["v_ref"] = torch.zeros(n, device=dev)
            self.metrics["path_progress"] = torch.zeros(n, device=dev)
            self.metrics["path_dist"] = torch.zeros(n, device=dev)
            self.metrics["recovering"] = torch.zeros(n, device=dev)
            self.metrics["replan_count"] = torch.zeros(n, device=dev)
            self.metrics["planner_path"] = torch.zeros(n, device=dev)

    def _speed_params(self) -> dict:
        from .trajectory_generator import TrajectoryGeneratorCfg

        g = TrajectoryGeneratorCfg(**self.cfg.generator_params)
        return {"v_max": g.v_max, "a_lat_max": g.a_lat_max, "a_acc": g.a_acc, "a_dec": g.a_dec, "lookahead_m": g.lookahead_m}

    def __str__(self) -> str:
        return (
            "WaypointPose2dCommand:\n"
            f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
            f"\tLevels: {len(self.stages) if self.stages else 1}\n"
            f"\tResampling time range: {self.cfg.resampling_time_range}"
        )

    # -- properties

    @property
    def pos_command_w(self) -> torch.Tensor:
        """今のウェイポイント (N, 3) [ワールド]。"""
        return self.waypoints_w[torch.arange(self.num_envs, device=self.device), self.waypoint_index]

    @property
    def prev_point_w(self) -> torch.Tensor:
        """今のウェイポイントの 1 つ前の点 (N, 2) (最初のウェイポイントでは経路の始点)。"""
        prev_idx = (self.waypoint_index - 1).clamp(min=0)
        prev = self.waypoints_w[torch.arange(self.num_envs, device=self.device), prev_idx, :2]
        return torch.where((self.waypoint_index == 0).unsqueeze(1), self.start_w, prev)

    @property
    def is_final_waypoint(self) -> torch.Tensor:
        if self.cfg.dense_path:  # 目標の点が終点に着いた (未解除の停止点があれば着かない)
            return self.carrot >= self.path_n - 1
        return self.waypoint_index >= self.num_waypoints - 1

    @property
    def command(self) -> torch.Tensor:
        """今のウェイポイントの相対位置 (N, 2) [body yaw 座標]。"""
        return self.pos_command_b

    def _tracked_xy(self) -> torch.Tensor:
        name = self.cfg.tracked_asset_name
        if name is not None and name in self._env.scene.keys():
            return self._env.scene[name].data.root_pos_w[:, :2]
        return self.robot.data.root_pos_w[:, :2]

    def _stage_list(self) -> list[dict]:
        if self.stages:
            return self.stages
        return [{
            "pos_x": self.cfg.ranges.pos_x, "pos_y": self.cfg.ranges.pos_y,
            "path_shape": self.cfg.path_shape, "shape_params": self.cfg.shape_params,
        }]

    # -- implementation

    def _update_metrics(self):
        self.metrics["ball_target_distance"] = torch.norm(self.pos_command_w[:, :2] - self._tracked_xy(), dim=1)
        self.metrics["waypoint_index"] = self.waypoint_index.float()

    def _make_local(self, stage: dict, n: int, sign: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """レベルの形の点列 (始点からの相対、(n, K, 2)) と点の数 (n,) を返す。"""
        shape = stage.get("path_shape", "straight")
        if shape in _LEGACY_SHAPES:
            return _legacy_path(shape, stage, n, sign, self.cfg, self.device)
        if shape in _LOCAL_SHAPES:
            pts = _local_path(shape, stage.get("shape_params", {}), n, self.device)
            pts = pts * torch.stack([torch.ones_like(sign), sign], dim=2)
            return pts, torch.full((n,), pts.shape[1], dtype=torch.long, device=self.device)
        raise ValueError(f"WaypointPose2dCommand: 未知の path_shape {shape!r} ({_PATH_SHAPES})")

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        stages = self._stage_list()
        levels = self.env_level[env_ids].clamp(max=len(stages) - 1) if self.stages else torch.zeros_like(env_ids)
        polyline = torch.rand(len(env_ids), device=self.device) < self.cfg.random_polyline_prob
        self.env_polyline[env_ids] = polyline
        start_all = self._tracked_xy()[env_ids].clone()
        wps_all = torch.zeros(len(env_ids), _MAX_WAYPOINTS, 2, device=self.device)
        cnt_all = torch.ones(len(env_ids), dtype=torch.long, device=self.device)

        for lv in torch.unique(levels).tolist():
            sel = torch.nonzero(levels == lv).flatten()
            n = len(sel)
            sign = torch.where(torch.rand(n, 1, device=self.device) < 0.5, -1.0, 1.0)
            pts, cnt = self._make_local(stages[lv], n, sign)
            # ランダムな折れ線: 同じレベルのコースと同じ長さ
            pl = polyline[sel]
            if pl.any():
                poly, pcnt = random_polyline(
                    n, path_length(pts, cnt), self.device,
                    min_seg=self.cfg.polyline_segment[0], max_seg=self.cfg.polyline_segment[1],
                    min_points=self.cfg.polyline_points[0], max_points=self.cfg.polyline_points[1],
                    max_turn_deg=self.cfg.polyline_max_turn_deg,
                )
                k = max(pts.shape[1], poly.shape[1])
                pts = torch.cat([pts, pts[:, -1:].expand(n, k - pts.shape[1], 2)], 1)
                poly = torch.cat([poly, poly[:, -1:].expand(n, k - poly.shape[1], 2)], 1)
                pts = torch.where(pl.view(n, 1, 1), poly, pts)
                cnt = torch.where(pl, pcnt, cnt)
            # 進行方向: ワールド +x、omni_prob の割合で全方位 (従来の形は _legacy_path の中で回し済み)
            psi = torch.where(
                torch.rand(n, device=self.device) < self.cfg.omni_prob,
                torch.empty(n, device=self.device).uniform_(-math.pi, math.pi),
                torch.zeros(n, device=self.device),
            )
            if stages[lv].get("path_shape", "straight") in _LEGACY_SHAPES:
                psi = torch.where(pl, psi, torch.zeros_like(psi))  # 従来の形の部分はすでに回してある
            c, s_ = torch.cos(psi).view(n, 1), torch.sin(psi).view(n, 1)
            rot = torch.stack([c * pts[..., 0] - s_ * pts[..., 1], s_ * pts[..., 0] + c * pts[..., 1]], dim=2)
            k = min(rot.shape[1], _MAX_WAYPOINTS)
            wps = rot[:, :k]
            # 点の数より後ろは最後の点で埋める
            last = wps[torch.arange(n, device=self.device), (cnt - 1).clamp(max=k - 1)]
            idx = torch.arange(_MAX_WAYPOINTS, device=self.device).unsqueeze(0)
            full = torch.cat([wps, last.unsqueeze(1).expand(n, _MAX_WAYPOINTS - k, 2)], 1)
            full = torch.where((idx < cnt.unsqueeze(1)).unsqueeze(2), full, last.unsqueeze(1))
            wps_all[sel] = full
            cnt_all[sel] = cnt.clamp(max=_MAX_WAYPOINTS)

        # 制限時間 = 経路の長さ ÷ time_limit_speed + time_limit_margin_s (time_limit_min_s〜time_limit_max_s)。
        # 遅くても完走できる時間にする (time_out は進級の判定で失敗に数えるため)。
        length = path_length(wps_all, cnt_all)
        self.path_length_m[env_ids] = length
        self.time_limit_s[env_ids] = (length / self.cfg.time_limit_speed + self.cfg.time_limit_margin_s).clamp(
            self.cfg.time_limit_min_s, self.cfg.time_limit_max_s
        )
        wps_all = wps_all + start_all.unsqueeze(1)
        z = self.robot.data.default_root_state[env_ids, 2].view(-1, 1, 1).expand(-1, _MAX_WAYPOINTS, 1)
        self.waypoints_w[env_ids] = torch.cat([wps_all, z], dim=2)
        self.num_waypoints[env_ids] = cnt_all
        self.waypoint_index[env_ids] = 0
        self.start_w[env_ids] = start_all
        self.last_advance_step[env_ids] = -(10**9)
        self.last_replan_step[env_ids] = -(10**9)
        if self.cfg.dense_path:
            self._resample_dense(env_ids, wps_all - start_all.unsqueeze(1), cnt_all, start_all)
        # 歩行の状態から始める env (events.reset_from_walk_snapshots、2026-11-14): 前回の行動を歩行の最後の行動にする。
        # action_manager の reset (行動を 0 にする) は event の後、command の reset の前なので、ここで入れる。
        pending = getattr(self._env, "_walk_snap_pending", None)
        if pending is not None:
            ids = env_ids[pending[env_ids]]
            if len(ids) > 0:
                act = getattr(self._env, "_walk_snap_action")[ids]
                self._env.action_manager._action[ids] = act
                self._env.action_manager._prev_action[ids] = act
                pending[ids] = False

    def _resample_dense(self, env_ids: torch.Tensor, rel: torch.Tensor, cnt: torch.Tensor, start: torch.Tensor):
        """dense_path: レベルの形の折れ線を等間隔の点列にして参照速度を付ける。generated_path_prob の割合はプールの軌道にする。"""
        cfg, dev = self.cfg, self.device
        m, sp, k = cfg.dense_max_points, cfg.dense_spacing, len(env_ids)
        poly = torch.cat([torch.zeros_like(rel[:, :1]), rel], 1)  # 始点 (0, 0) を先頭に
        pts, n_pts = densify_polyline(poly, cnt + 1, sp, m)
        v, _ = path_speed_profile(pts, n_pts, sp, self.speed_params)
        hold = torch.zeros(k, m, device=dev)
        gen = torch.zeros(k, dtype=torch.bool, device=dev)
        planner = torch.zeros(k, dtype=torch.bool, device=dev)
        # 頂点の印: レベルの形の折れ線は全部の点 (頂点と終点)。生成した軌道は終点だけ (下で上書き)
        vmask = vertex_indices_mask(rel, cnt, sp, m)
        pools = self.pools or ([self.pool] if self.pool is not None else None)
        if pools is not None:
            gen = torch.rand(k, device=dev) < cfg.generated_path_prob
            g = torch.nonzero(gen).flatten()
            if len(g) > 0:
                # env のレベルのプールから選ぶ (プールが 1 つなら全部そこから)
                lv = self.env_level[env_ids[g]].clamp(max=len(pools) - 1).cpu() if self.pools else torch.zeros(len(g), dtype=torch.long)
                picked = {key: torch.empty((len(g),) + val.shape[1:], dtype=val.dtype) for key, val in pools[0].items()}
                for l in torch.unique(lv).tolist():
                    sel = torch.nonzero(lv == l).flatten()
                    j = torch.randint(0, len(pools[l]["count"]), (len(sel),))
                    for key, val in pools[l].items():
                        picked[key][sel] = val[j]
                picked = {key: val.to(dev) for key, val in picked.items()}
                if cfg.planner_polyline_prob > 0.0:
                    # 経路計画に近い折れ線 (2026-12-06)。プールの軌道と同じ時間になるように切る
                    pl = torch.rand(len(g), device=dev) < cfg.planner_polyline_prob
                    planner[g[pl]] = True
                    if pl.any():
                        self._planner_paths(picked, pl)
                gp = picked["points"]
                # 左右をランダムに反転し、omni_prob の割合で進行方向を全方位にする (レベルの形と同じ)
                sign = torch.where(torch.rand(len(g), 1, device=dev) < 0.5, -1.0, 1.0)
                psi = torch.where(
                    torch.rand(len(g), device=dev) < cfg.omni_prob,
                    torch.empty(len(g), device=dev).uniform_(-math.pi, math.pi),
                    torch.zeros(len(g), device=dev),
                ).view(-1, 1)
                if self.terrain_half is not None:
                    sign, psi = self._fit_orientation(gp, picked["count"], start[g], sign, psi)
                gp = torch.stack([gp[..., 0], gp[..., 1] * sign], 2)
                c, s_ = torch.cos(psi), torch.sin(psi)
                pts[g] = torch.stack([c * gp[..., 0] - s_ * gp[..., 1], s_ * gp[..., 0] + c * gp[..., 1]], 2)
                v[g] = picked["speeds"]
                hold[g] = picked["hold_s"]
                n_pts[g] = picked["count"]
                vm_g = torch.zeros(len(g), m, dtype=torch.bool, device=dev)
                vm_g[torch.arange(len(g), device=dev), (picked["count"] - 1).clamp(0, m - 1)] = True
                if "vertex_mask" in picked:
                    vm_g = vm_g | picked["vertex_mask"]
                vmask[g] = vm_g
                # 制限時間 = 参照速度どおりの時間 × scale + margin (上限 generated_time_limit_max_s)
                ids_g = env_ids[g]
                self.time_limit_s[ids_g] = (picked["time_s"] * cfg.generated_time_limit_scale + cfg.time_limit_margin_s).clamp(
                    max=cfg.generated_time_limit_max_s
                )
                self.path_length_m[ids_g] = torch.norm(gp[:, 1:] - gp[:, :-1], dim=2).sum(1)
        if cfg.speed_stages:
            # 速さのカリキュラム (2026-11-28): env の段の v_max / a_lat_max / a_acc / a_dec で参照速度を作り直す
            # (プールの speeds は段 0 の値で作ったもの)。停止点はそのまま。生成した軌道は制限時間も作り直す。
            st = self.env_speed_stage[env_ids].clamp(max=len(cfg.speed_stages) - 1)
            prm = {"lookahead_m": self.speed_params["lookahead_m"]}
            for key in ("v_max", "a_lat_max", "a_acc", "a_dec"):
                tab = torch.tensor([float(x[key]) for x in cfg.speed_stages], device=dev)
                prm[key] = tab[st]
            v, t_all = path_speed_profile(pts, n_pts, sp, prm, hold=hold)
            if gen.any():
                ids_g = env_ids[gen]
                self.time_limit_s[ids_g] = (t_all[gen] * cfg.generated_time_limit_scale + cfg.time_limit_margin_s).clamp(
                    max=cfg.generated_time_limit_max_s
                )
        self.env_generated[env_ids] = gen
        if not self.pools:
            self.env_polyline[env_ids] = self.env_polyline[env_ids] | gen  # 進級の判定に数えない
        self.path_w[env_ids] = pts + start.unsqueeze(1)
        self.path_v[env_ids] = v
        self.path_hold[env_ids] = hold
        self.path_n[env_ids] = n_pts
        self.progress[env_ids] = 0
        self.stop_timer[env_ids] = 0.0
        self.path_dist[env_ids] = 0.0
        self.recovering[env_ids] = False
        self.recover_timer[env_ids] = 0.0
        has = hold > 0.0
        self.stop_idx[env_ids] = torch.where(has.any(1), has.float().argmax(1), torch.full_like(n_pts, m))
        vmask = vmask & (torch.arange(m, device=dev).unsqueeze(0) < n_pts.unsqueeze(1))
        vmask[torch.arange(k, device=dev), n_pts - 1] = True  # 終点も頂点 (作り直しのつなぐ先の最後)
        self.vertex_mask[env_ids] = vmask
        self.env_planner[env_ids] = planner
        self.replan_timer[env_ids] = 1e9
        self.replan_count[env_ids] = 0.0
        self.replanned[env_ids] = False
        self._dense_targets(env_ids)

    def _planner_paths(self, picked: dict, pl: torch.Tensor):
        """picked (プールから選んだ軌道) の pl の行を、経路計画に近い折れ線 (planner_legs) に置き換える (2026-12-06)。

        長さは、参照速度どおりに走った時間がプールの軌道の時間 (time_s) と同じくらいになるように決める:
        まずプールの軌道と同じ長さで切って時間 t1 を出し、長さ × time_s / t1 で切り直す (leg の乱数は同じ)。
        picked の points / speeds / hold_s / count / time_s を書き換え、vertex_mask (頂点と終点の印) を足す。
        """
        cfg, dev = self.cfg, self.device
        m, sp = cfg.dense_max_points, cfg.dense_spacing
        rows = torch.nonzero(pl).flatten()
        r = len(rows)
        legs = planner_legs(r, dev, cfg.planner_max_legs, cfg.planner_leg_length, cfg.planner_obstacle_radius,
                            cfg.planner_vertex_probs, cfg.planner_junction_turn_deg)
        gp, cnt = picked["points"][rows], picked["count"][rows]
        length = (torch.norm(gp[:, 1:] - gp[:, :-1], dim=2) * (torch.arange(m - 1, device=dev).unsqueeze(0) < (cnt - 1).unsqueeze(1))).sum(1)
        target_t = picked["time_s"][rows]

        def build(target_len):
            pts, pc = truncate_legs(legs, target_len)
            dense, n_pts = densify_polyline(torch.cat([torch.zeros_like(pts[:, :1]), pts], 1), pc + 1, sp, m)
            v, t = path_speed_profile(dense, n_pts, sp, self.speed_params)
            return pts, pc, dense, n_pts, v, t

        *_, t1 = build(length)
        pts, pc, dense, n_pts, v, t = build((length * target_t / t1.clamp(min=1e-3)).clamp(min=1.0))
        picked["points"][rows] = dense
        picked["speeds"][rows] = v
        picked["hold_s"][rows] = 0.0
        picked["count"][rows] = n_pts.to(picked["count"].dtype)
        picked["time_s"][rows] = t.to(picked["time_s"].dtype)
        vm = torch.zeros(len(pl), m, dtype=torch.bool, device=dev)
        vm[rows] = vertex_indices_mask(pts, pc, sp, m)
        picked["vertex_mask"] = vm

    def _fit_orientation(self, gp, count, start, sign, psi):
        """生成した軌道 gp (g, m, 2) の向きを、全部の点 (count まで) が地面の内側 (terrain_half) に入るように選ぶ。
        候補 0 は渡された (sign, psi)、残りは左右の反転と方位を一様に選ぶ。入る候補のうち最初のもの、
        どれも入らなければ端からの余裕が一番大きいもの。"""
        g, t, dev = len(gp), self.cfg.generated_orient_tries, self.device
        signs = torch.cat([sign, torch.where(torch.rand(g, t - 1, device=dev) < 0.5, -1.0, 1.0)], 1)  # (g, t)
        psis = torch.cat([psi, torch.empty(g, t - 1, device=dev).uniform_(-math.pi, math.pi)], 1)
        x, y = gp[:, None, :, 0], gp[:, None, :, 1] * signs[..., None]  # (g, t, m)
        c, s_ = torch.cos(psis)[..., None], torch.sin(psis)[..., None]
        wx = c * x - s_ * y + start[:, None, None, 0]
        wy = s_ * x + c * y + start[:, None, None, 1]
        hx, hy = self.terrain_half
        slack = torch.minimum(hx - wx.abs(), hy - wy.abs())
        valid = torch.arange(gp.shape[1], device=dev) < count.to(dev)[:, None, None]
        slack = torch.where(valid, slack, torch.full_like(slack, float("inf"))).min(2).values  # (g, t)
        fits = slack >= 0.0
        best = torch.where(fits.any(1), fits.float().argmax(1), slack.argmax(1))
        ar = torch.arange(g, device=dev)
        return signs[ar, best].view(-1, 1), psis[ar, best].view(-1, 1)

    def _dense_targets(self, ids: torch.Tensor):
        """dense_path: progress と停止点から、目標の点・参照速度・経路の向きを決める。"""
        cfg = self.cfg
        last = self.path_n[ids] - 1
        ahead = int(round(cfg.lookahead_m / cfg.dense_spacing))
        p = self.progress[ids]
        carrot = torch.minimum(torch.minimum(p + ahead, last), self.stop_idx[ids])
        self.carrot[ids] = carrot
        self.v_ref[ids] = self.path_v[ids, carrot]
        # ボールの位置の参照速度。停止点の stop_radius 以内では 0 (止めて待つ)。それ以外は下限 ball_ref_speed_min
        # (終点の stop_radius 以内では下限をかけない)
        near_stop = (self.stop_idx[ids] < self.path_n[ids]) & ((self.stop_idx[ids] - p).float() * cfg.dense_spacing < cfg.stop_radius)
        near_end = (last - p).float() * cfg.dense_spacing < cfg.stop_radius
        v_ball = torch.where(near_end, self.path_v[ids, p], self.path_v[ids, p].clamp(min=cfg.ball_ref_speed_min))
        self.v_ref_ball[ids] = torch.where(near_stop, torch.zeros_like(v_ball), v_ball)
        a = torch.minimum(p, last - 1)
        t = self.path_w[ids, a + 1] - self.path_w[ids, a]
        self.path_tangent[ids] = t / torch.norm(t, dim=1, keepdim=True).clamp(min=1e-6)
        self.ball_vel_dir[ids] = self.path_tangent[ids]
        if cfg.ball_vel_dir_to_carrot:
            # 2026-12-02: 戻り中でなくても、ボールの速度の目標の向きをボール → 目標の点 (Pure Pursuit) にする。
            # 接線のままだと、経路から横にずれても経路と平行に進めば満点で、ずれを戻す理由がなかった。
            # 目標の点がボールのすぐ近く (終点・停止点の手前) では向きが定まらないので接線のまま。
            to_c = self.path_w[ids, carrot] - self._tracked_xy()[ids]
            d = torch.norm(to_c, dim=1, keepdim=True)
            self.ball_vel_dir[ids] = torch.where(
                d > cfg.ball_vel_dir_min_dist_m, to_c / d.clamp(min=1e-6), self.path_tangent[ids]
            )
        # 戻り中: 参照速度は recover_speed、ボールの速度の目標の向きはボール → 目標の点
        rec = self.recovering[ids]
        if rec.any():
            to_c = self.path_w[ids, carrot] - self._tracked_xy()[ids]
            to_c = to_c / torch.norm(to_c, dim=1, keepdim=True).clamp(min=1e-6)
            self.ball_vel_dir[ids] = torch.where(rec.unsqueeze(1), to_c, self.path_tangent[ids])
            self.v_ref[ids] = torch.where(rec, torch.full_like(self.v_ref[ids], cfg.recover_speed), self.v_ref[ids])
            self.v_ref_ball[ids] = torch.where(rec, torch.full_like(self.v_ref_ball[ids], cfg.recover_speed), self.v_ref_ball[ids])
        self.waypoints_w[ids, 0, :2] = self.path_w[ids, carrot]
        self.num_waypoints[ids] = 1
        self.waypoint_index[ids] = 0

    def _dense_step(self):
        """dense_path の毎ステップの更新: ボールに一番近い点 (前向きに progress_search_m まで探す)、停止の解除、目標の点。"""
        cfg, n, m = self.cfg, self.num_envs, self.cfg.dense_max_points
        ar = torch.arange(n, device=self.device)
        ball_xy = self._tracked_xy()
        span = int(round(cfg.progress_search_m / cfg.dense_spacing))
        cand = self.progress.unsqueeze(1) + torch.arange(span + 1, device=self.device).unsqueeze(0)
        cand = torch.minimum(cand, torch.minimum(self.path_n - 1, self.stop_idx).unsqueeze(1))  # 未解除の停止点は越えない
        dist = torch.norm(self.path_w[ar.unsqueeze(1), cand] - ball_xy.unsqueeze(1), dim=2)
        dmin, amin = dist.min(1)
        nearest = cand[ar, amin]
        self.path_dist = dmin
        if cfg.recover_enter_m is not None:
            # 戻り中は progress を止める (目標の点が先へ進まない)。recover_exit_m 未満で戻れたら一番近い点へ進める
            self.recovering = torch.where(self.recovering, dmin >= cfg.recover_exit_m, dmin > cfg.recover_enter_m)
            self.recover_timer = torch.where(self.recovering, self.recover_timer + self._env.step_dt, torch.zeros_like(self.recover_timer))
            self.progress = torch.where(self.recovering, self.progress, nearest)
        else:
            self.progress = nearest
        # 停止: ボールが停止点から stop_radius 以内で、速さ stop_speed 未満の状態が path_hold 秒続いたら解除
        pending = self.stop_idx < self.path_n
        si = self.stop_idx.clamp(max=m - 1)
        name = cfg.tracked_asset_name
        speed = (self._env.scene[name].data.root_lin_vel_w[:, :2].norm(dim=1) if name in self._env.scene.keys()
                 else torch.zeros(n, device=self.device))
        ok = pending & (torch.norm(ball_xy - self.path_w[ar, si], dim=1) < cfg.stop_radius) & (speed < cfg.stop_speed)
        self.stop_timer = torch.where(ok, self.stop_timer + self._env.step_dt, torch.zeros_like(self.stop_timer))
        release = ok & (self.stop_timer >= self.path_hold[ar, si])
        if release.any():
            later = (torch.arange(m, device=self.device).unsqueeze(0) > self.stop_idx.unsqueeze(1)) & (self.path_hold > 0.0)
            nxt = torch.where(later.any(1), later.float().argmax(1), torch.full_like(self.stop_idx, m))
            self.stop_idx = torch.where(release, nxt, self.stop_idx)
            self.stop_timer = torch.where(release, torch.zeros_like(self.stop_timer), self.stop_timer)
        # 経路の作り直し (2026-12-06)
        self.replanned[:] = False
        if cfg.replan_dist_m is not None:
            self.replan_timer += self._env.step_dt
            trig = (self.path_dist >= cfg.replan_dist_m) & (self.replan_timer >= cfg.replan_lockout_s)
            ids = torch.nonzero(trig).flatten()
            if len(ids) > 0:
                self._replan_from_ball(ids)
        self.metrics["replan_count"] = self.replan_count.clone()
        self.metrics["planner_path"] = self.env_planner.float()
        self._dense_targets(ar)
        self.metrics["v_ref"] = self.v_ref.clone()
        self.metrics["path_progress"] = self.progress.float() / (self.path_n - 1).clamp(min=1).float()
        self.metrics["path_dist"] = self.path_dist.clone()
        self.metrics["recovering"] = self.recovering.float()

    def _replan_from_ball(self, ids: torch.Tensor):
        """経路を今のボールの位置から作り直す (2026-12-06、cfg.replan_dist_m)。

        つなぐ先の点 (anchor): 折れ線の経路 (env_planner) は一番近い点より先の最初の頂点 (無ければ終点)、
        曲線の経路は一番近い点から replan_curve_anchor_m 先の点。新しい点列 = ボール → anchor の直線
        (dense_spacing 以下の等間隔) + 元の点列の anchor から終点まで。頂点の印と停止もずらす。
        参照速度は始点を v_ref (前の目標の点の参照速度) にして作り直す。progress は 0、制限時間はそのまま。
        """
        cfg, dev = self.cfg, self.device
        m, sp, k = cfg.dense_max_points, cfg.dense_spacing, len(ids)
        rk = torch.arange(k, device=dev)
        P, N, p = self.path_w[ids], self.path_n[ids], self.progress[ids]
        last = N - 1
        ball = self._tracked_xy()[ids]
        idx = torch.arange(m, device=dev).unsqueeze(0)
        vm = self.vertex_mask[ids]
        cand = vm & (idx > p.unsqueeze(1)) & (idx <= last.unsqueeze(1))
        anchor_poly = torch.where(cand.any(1), cand.float().argmax(1), last)
        anchor_curve = torch.minimum(p + int(round(cfg.replan_curve_anchor_m / sp)), last)
        anchor = torch.where(self.env_planner[ids], anchor_poly, anchor_curve)
        A = P[rk, anchor]
        nl = torch.ceil(torch.norm(A - ball, dim=1) / sp).long().clamp(min=1)  # 直線の部分の点の数 (anchor を含まない)
        new_n = (nl + N - anchor).clamp(max=m)
        is_leg = idx < nl.unsqueeze(1)
        frac = (idx.float() / nl.unsqueeze(1).float()).clamp(max=1.0)
        leg = ball.unsqueeze(1) + (A - ball).unsqueeze(1) * frac.unsqueeze(2)
        src = (anchor.unsqueeze(1) + idx - nl.unsqueeze(1)).clamp(0, m - 1)
        new = torch.where(is_leg.unsqueeze(2), leg, torch.gather(P, 1, src.unsqueeze(2).expand(-1, -1, 2)))
        tail = idx >= (new_n - 1).unsqueeze(1)
        new = torch.where(tail.unsqueeze(2), P[rk, last].unsqueeze(1), new)  # 終点 (ゴール) は動かさない
        vm_new = ~is_leg & torch.gather(vm, 1, src) & ~tail
        vm_new[rk, new_n - 1] = True
        hold = torch.where(is_leg | tail, torch.zeros_like(P[..., 0]), torch.gather(self.path_hold[ids], 1, src))
        params = self.speed_params
        if cfg.speed_stages:
            st = self.env_speed_stage[ids].clamp(max=len(cfg.speed_stages) - 1)
            params = {"lookahead_m": self.speed_params["lookahead_m"]}
            for key in ("v_max", "a_lat_max", "a_acc", "a_dec"):
                params[key] = torch.tensor([float(x[key]) for x in cfg.speed_stages], device=dev)[st]
        v, _ = path_speed_profile(new, new_n, sp, params, hold=hold, v_start=self.v_ref[ids])
        self.path_w[ids] = new
        self.path_v[ids] = v
        self.path_hold[ids] = hold
        self.path_n[ids] = new_n
        self.vertex_mask[ids] = vm_new
        self.progress[ids] = 0
        self.path_dist[ids] = 0.0
        has = hold > 0.0
        self.stop_idx[ids] = torch.where(has.any(1), has.float().argmax(1), torch.full_like(new_n, m))
        self.stop_timer[ids] = 0.0
        self.replan_timer[ids] = 0.0
        self.replan_count[ids] += 1.0
        self.replanned[ids] = True
        self.last_replan_step[ids] = int(self._env.common_step_counter)

    def _update_command(self):
        if self.cfg.dense_path:
            self._dense_step()
        else:
            # 通過判定 (最終ウェイポイントでは進まない)
            reached, crossed = waypoint_passed(
                self._tracked_xy(), self.pos_command_w[:, :2], self.prev_point_w, self.cfg.waypoint_reach_radius,
                self.cfg.pass_line_max_distance,
            )
            advance = (reached | crossed) & ~self.is_final_waypoint
            if advance.any():
                self.pass_count["reached"] += int((advance & reached).sum())
                self.pass_count["crossed"] += int((advance & ~reached).sum())
                self.waypoint_index = torch.where(advance, self.waypoint_index + 1, self.waypoint_index)
                self.last_advance_step[advance] = int(self._env.common_step_counter)
        target_vec = self.pos_command_w - self.robot.data.root_pos_w
        self.pos_command_b[:] = math_utils.quat_apply_inverse(
            math_utils.yaw_quat(self.robot.data.root_quat_w), target_vec
        )[:, :2]

    def replan(self, env_ids: torch.Tensor, offset_range: tuple[float, float]) -> None:
        """経路を計画し直す: 新しいウェイポイント列を「今のボール位置を始点、未通過の点を先頭」にし、途中の点を横にずらす。

        実機の推論ノードと同じ扱いにする: 戦略が経路を計画し直すとウェイポイント列が入れ替わり、最初の
        ウェイポイントの 1 つ前の点 P (通過判定に使う) は「経路を作った時点のボール位置」になる。そこで
        (1) 通過済みの点を落として残りを先頭に詰め (今のウェイポイントが index 0)、(2) 始点 = 今のボール位置にし、
        (3) 残りの途中の点 (最終の手前まで) を横にずらす。ずらす量は env ごとに 1 つ (大きさ U(offset_range)、
        向きは左右ランダム) で、各点の「入ってきた区間」に垂直な向き (迂回路のように残りがまとめて横に動く)。
        最終目標は動かさない。制限時間はエピソードの開始時のまま。
        """
        if len(env_ids) == 0 or self.cfg.dense_path:  # dense_path では経路の引き直しはまだ入れていない
            return
        # (1)(2) 通過済みの点を落とし、始点を今のボール位置にする
        k_all = self.waypoints_w.shape[1]
        idx0 = self.waypoint_index[env_ids]
        src = (torch.arange(k_all, device=self.device).unsqueeze(0) + idx0.unsqueeze(1)).clamp(max=k_all - 1)
        self.waypoints_w[env_ids] = torch.gather(self.waypoints_w[env_ids], 1, src.unsqueeze(2).expand(-1, -1, 3))
        self.num_waypoints[env_ids] = self.num_waypoints[env_ids] - idx0
        self.waypoint_index[env_ids] = 0
        self.start_w[env_ids] = self._tracked_xy()[env_ids]
        # (3) 途中の点を横にずらす
        wps = self.waypoints_w[env_ids, :, :2]  # (m, K, 2)
        m, k = wps.shape[0], wps.shape[1]
        prev = torch.cat([self.start_w[env_ids].unsqueeze(1), wps[:, :-1]], 1)
        seg = wps - prev
        normal = torch.stack([-seg[..., 1], seg[..., 0]], dim=2) / torch.norm(seg, dim=2, keepdim=True).clamp(min=1e-6)
        idx = torch.arange(k, device=self.device).unsqueeze(0)
        movable = (idx >= self.waypoint_index[env_ids].unsqueeze(1)) & (idx < (self.num_waypoints[env_ids] - 1).unsqueeze(1))
        amount = torch.empty(m, 1, device=self.device).uniform_(*offset_range)
        amount = amount * torch.where(torch.rand(m, 1, device=self.device) < 0.5, -1.0, 1.0)
        moved = wps + normal * (amount * movable).unsqueeze(2)
        self.waypoints_w[env_ids, :, :2] = moved
        self.last_replan_step[env_ids] = int(self._env.common_step_counter)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_visualizer"):
                self.goal_visualizer = VisualizationMarkers(self.cfg.goal_visualizer_cfg)
            self.goal_visualizer.set_visibility(True)
        elif hasattr(self, "goal_visualizer"):
            self.goal_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        self.goal_visualizer.visualize(translations=self.pos_command_w)


@configclass
class WaypointPose2dCommandCfg(CommandTermCfg):
    """:class:`WaypointPose2dCommand` の設定。"""

    class_type: type = WaypointPose2dCommand

    asset_name: str = MISSING
    """ロボットのシーン名。"""

    tracked_asset_name: str | None = "soccer_ball"
    """経路の始点・通過判定に使うシーン要素 (ボール)。無ければロボットを使う。"""

    @configclass
    class Ranges:
        pos_x: tuple[float, float] = MISSING
        """始点からの目標点の x オフセット [m] (ワールド軸、従来の形)。"""
        pos_y: tuple[float, float] = MISSING
        """始点からの目標点の y オフセット [m] (ワールド軸、従来の形)。"""

    ranges: Ranges = MISSING
    """カリキュラムが無いときに使う 1 レベル分の設定 (path_shape / shape_params と組で使う)。"""

    path_shape: str = "straight"
    """カリキュラムが無いときの経路の形。"""

    shape_params: dict = {}
    """カリキュラムが無いときの、ローカル座標で作る形の大きさの範囲。"""

    omni_prob: float = 0.25
    """進行方向を全方位にする割合 (ボールの後方・横の目標)。"""

    far_prob: float = 0.1
    """従来の形で、目標の距離をそのレベルの上限の 1〜far_scale 倍にする割合。"""

    far_scale: float = 2.0

    random_polyline_prob: float = 0.2
    """エピソードをランダムな折れ線 (同じレベルのコースと同じ長さ) にする割合。"""

    polyline_segment: tuple[float, float] = (0.5, 3.0)
    """ランダムな折れ線の区間の長さ [m]。"""

    polyline_points: tuple[int, int] = (2, 5)
    """ランダムな折れ線の点の数 (始点を含まない)。"""

    polyline_max_turn_deg: float = 90.0
    """ランダムな折れ線の 1 か所の曲がりの最大 [deg] (0〜この値、左右ランダム)。"""

    waypoint_reach_radius: float = 0.3
    """ボールがこの距離 [m] 以内に入ったら次のウェイポイントへ進む (垂直な線を越えた場合も進む)。"""

    time_limit_speed: float = 0.5
    """制限時間 = 経路の長さ ÷ この速さ [m/s] + time_limit_margin_s。遅くても完走できる時間にする。"""

    time_limit_margin_s: float = 5.0

    time_limit_min_s: float = 30.0

    time_limit_max_s: float = 60.0
    """制限時間の上限。環境の episode_length_s はこれ以上にしておくこと。"""

    pass_line_max_distance: float | None = None
    """「入ってきた区間に垂直な線を越えた」で通過とみなすのを、ウェイポイントから この距離 [m] 以内に限る。
    None で制限なし。"""

    curve_offset_frac: float = 0.25
    """curve: 中間点を S→G の長さのこの割合だけ横にずらす。"""

    z_amplitude: float = 1.0
    """z_shape: 1/3・2/3 点を横にずらす量 [m]。"""

    # ---- 2026-11-04: 曲率と参照速度の方式 ----

    dense_path: bool = False
    """True: 経路を dense_spacing ごとの点列にし、ボールから経路に沿って lookahead_m 先の点を目標にする (Pure Pursuit)。
    参照速度 (v_ref、v_ref_ball) も作る。ウェイポイントの通過判定と経路の引き直しは使わない。"""

    dense_spacing: float = 0.1
    """点列の間隔 [m]。"""

    dense_max_points: int = 640
    """点列の点の数の上限 (0.1m 間隔で 64m)。"""

    lookahead_m: float = 0.7
    """目標の点 = ボールに一番近い点から経路に沿ってこの距離 [m] 先。"""

    progress_search_m: float = 2.0
    """ボールに一番近い点を、今の点から前向きにこの距離 [m] まで探す (ループで別の場所に飛ばないように)。"""

    stop_radius: float = 0.3
    """停止点: ボールがこの距離 [m] 以内で"""

    stop_speed: float = 0.1
    """速さこの値 [m/s] 未満の状態が停止時間続いたら、停止を解除して先へ進む。"""

    ball_ref_speed_min: float = 0.0
    """ボールの位置の参照速度 (v_ref_ball、ball_velocity_tracking の報酬で使う) の下限 [m/s]。停止点と終点の
    stop_radius 以内では下限をかけず、プロファイルどおり (停止点では 0)。始点の v = 0 でボールを止めたまま
    報酬が最大になる局所解を避ける (2026-11-05)。観測の ref_speed (目標の点の v_ref) には効かない。"""

    generated_path_prob: float = 0.0
    """エピソードを trajectory_generator の軌道 (プール) にする割合。0 ならプールを作らない (評価はレベルの形のまま)。"""

    generated_bounds_margin_m: float | None = 1.5
    """生成した軌道の向き (回転・左右の反転) を generated_orient_tries 通り試し、全部の点が地面の端からこの距離 [m]
    以上内側に入るものを使う (最初の候補は従来どおりの選び方)。どれも入らなければ端からの余裕が一番大きいもの。
    None または地面が terrain_generator でない (平面) なら試さない。20〜40 m の軌道が地面 (±25 m) の外へ出て、
    ロボットとボールが端から落ちるのを避ける (2026-11-07)。"""

    generated_orient_tries: int = 32

    generator_levels: list[dict] | None = None
    """カリキュラムのレベルごとの TrajectoryGeneratorCfg の上書き (generator_params の上に重ねる)。None なら
    プールは 1 つ (generator_pool_size 本)。指定すると、レベルごとに generator_pool_size_per_level 本のプールを作り、
    生成した軌道を env のレベル (env_level、dribble_target_range_curriculum が決める) のプールから選ぶ。
    このときは生成した軌道のエピソードも進級の判定に数える (2026-11-09)。"""

    generator_pool_size_per_level: int = 2000

    recover_enter_m: float | None = None
    """軌道に戻る動作 (2026-11-09)。ボールと経路の距離 (progress から前方 progress_search_m の点の中の最小) が
    この値 [m] を超えたら「戻り中」。戻り中は progress を止め (目標の点は先へ進まない)、参照速度は recover_speed、
    ボールの速度の目標の向きはボール → 目標の点。recover_exit_m 未満になったら戻れた (progress をそこへ進める)。
    None で無効 (従来どおり、外れても progress は一番近い点へ進む)。"""

    recover_exit_m: float = 0.15

    recover_timeout_s: float = 5.0
    """戻り中がこの時間 [s] 続いたら失敗 (terminations.off_path_dribble)。"""

    ball_vel_dir_to_carrot: bool = False
    """True: 戻り中でなくても、ボールの速度の目標の向き (rewards.ball_velocity_tracking) をボール → 目標の点にする
    (2026-12-02)。False は従来どおり経路の接線 (戻り中だけボール → 目標の点)。"""

    ball_vel_dir_min_dist_m: float = 0.1
    """ball_vel_dir_to_carrot で、ボールと目標の点の距離がこれ未満なら接線を使う (向きが定まらないため)。"""

    recover_max_m: float = 2.0
    """戻り中にボールと経路の距離がこの値 [m] を超えたら失敗。"""

    recover_speed: float = 0.3
    """戻り中の参照速度 [m/s] (観測の ref_speed と ball_velocity_tracking の両方)。"""

    # ---- 2026-12-06: 経路の作り直し (実機の戦略と同じく、ずれたらボールから経路を作り直す) ----

    replan_dist_m: float | None = None
    """ボールと経路の距離がこの値 [m] 以上で経路を作り直す (recover_enter_m は None にして使う)。None で作り直さない。
    新しい経路: 折れ線の経路 (env_planner) はボール → 残りの頂点 (次の頂点から終点まで)、曲線の経路はボール →
    元の経路の replan_curve_anchor_m 先の点 → 元の経路の残り。参照速度は v² = 前の v_ref² から始める。
    制限時間は延ばさない。作り直したステップの次の報酬では、経路に沿ったポテンシャル形式の報酬を 0 にする。"""

    replan_lockout_s: float = 0.5
    """作り直したあと、この時間 [s] は作り直さない。"""

    replan_curve_anchor_m: float = 1.0
    """曲線の経路の作り直しで、ボールからつなぐ元の経路の点 (一番近い点からこの距離 [m] 先)。"""

    planner_polyline_prob: float = 0.0
    """生成した軌道 (プール) のエピソードのうち、経路計画に近い折れ線 (planner_legs) に置き換える割合。
    長さはプールの軌道と同じ時間 (参照速度どおりに走った時間) になるように切る。"""

    planner_leg_length: tuple[float, float] = (2.0, 6.0)

    planner_obstacle_radius: float = 0.8

    planner_vertex_probs: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    """1 本の leg の頂点の数 0 / 1 / 2 個の割合。"""

    planner_junction_turn_deg: float = 90.0

    planner_max_legs: int = 24

    generator_no_stops: bool = False
    """True: trajectory_generator の軌道に停止を入れない (segment_probs の停止を 0、2026-12-06)。"""

    generator_params: dict = {}
    """TrajectoryGeneratorCfg の上書き (waypoint_spacing は dense_spacing を使う)。参照速度の式 (v_max, a_lat_max,
    a_acc, a_dec, lookahead_m) はレベルの形の点列にも同じものを使う。"""

    generator_pool_size: int = 20000

    generator_pool_seed: int = 0

    generator_pool_cache_dir: str | None = "~/.cache/isaaclab_k1_locomotion"
    """プールの保存先 (cfg・本数・seed が同じなら読み直す)。None で保存しない。"""

    generated_time_limit_scale: float = 1.3
    """生成した軌道の制限時間 = 参照速度どおりの時間 × この値 + time_limit_margin_s。"""

    generated_time_limit_max_s: float = 90.0
    """生成した軌道の制限時間の上限。環境の episode_length_s はこれ以上にしておくこと。"""

    speed_stages: list[dict] | None = None
    """速さのカリキュラムの段 (2026-11-28)。段ごとに {"v_max", "a_lat_max", "a_acc", "a_dec"}。None なら使わない。
    指定すると、リセットのたびに env の段 (:attr:`env_speed_stage`、curriculums.speed_stage_curriculum が決める) の値で
    参照速度と、生成した軌道の制限時間を作り直す。"""

    goal_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/dribble_target",
        markers={
            "goal": sim_utils.SphereCfg(
                radius=0.15, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.1))
            )
        },
    )
