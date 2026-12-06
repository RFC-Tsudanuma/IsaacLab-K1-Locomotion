# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# observations.py

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from .events import get_gait_phase
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

##
# Helper Functions
##

def phase_obs(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    cmd_threshold: float = 0.1,
    low_speed: float = 1.0,
    high_speed: float = 1.8,
    low_freq: float = 1.5,
    high_freq: float = 2.0,
    lateral_low: float = 0.5,
    lateral_gain: float = 0.0,
    forward_low: float = 1.5,
    forward_gain: float = 0.0,
) -> torch.Tensor:
    """現在の歩行位相を sin/cos で返す (左足, 右足の計4次元)。

    位相の周波数は速度コマンドのノルムに応じて線形遷移する
    (:func:`mdp.events.compute_cmd_phase_freq` 参照)。
    コマンド速度が ``cmd_threshold`` 未満のときは位相をゼロで埋め、
    停止すべき状況であることをポリシーに明示する。
    """
    phase_left = get_gait_phase(
        env, command_name, low_speed, high_speed, low_freq, high_freq,
        lateral_low, lateral_gain, forward_low, forward_gain,
    )
    phase_right = phase_left + math.pi

    phase = torch.stack([
        torch.sin(phase_left), torch.cos(phase_left),
        torch.sin(phase_right), torch.cos(phase_right),
    ], dim=1)

    cmd = env.command_manager.get_command(command_name)
    cmd_speed = torch.norm(cmd[:, :3], dim=1, keepdim=True)
    is_stopped = cmd_speed < cmd_threshold
    phase = torch.where(is_stopped, torch.zeros_like(phase), phase)

    return phase

def ball_vel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """ボールの線速度を、ロボットの base yaw frame で返す (x: 前後, y: 左右)。"""
    ball: Articulation = env.scene["soccer_ball"]
    robot: Articulation = env.scene[asset_cfg.name]
    vel_w = ball.data.root_com_vel_w[:, :3]
    vel_b = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), vel_w)
    return vel_b[:, :2]

def ball_pos_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """ボールとロボットの相対位置を、ロボットの base yaw frame で返す (x: 前後, y: 左右)。"""
    ball: Articulation = env.scene["soccer_ball"]
    robot: Articulation = env.scene[asset_cfg.name]
    offset_w = ball.data.root_pos_w[:, :3] - robot.data.root_pos_w[:, :3]
    offset_b = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), offset_w)
    return offset_b[:, :2]


def last_high_action(
    env: ManagerBasedRLEnv,
    action_dim: int = 3,
) -> torch.Tensor:
    """前回ステップで上位ポリシーが出力した行動 (歩行コマンド) を返す。

    ``HierarchicalVecEnvWrapper`` が毎ステップ ``env._prev_high_action``
    (shape ``(num_envs, action_dim)``) を更新する。リセット時は
    :func:`mdp.events.reset_prev_high_action` で対象 env のスロットが 0 にされる。
    未初期化のときは 0 を返す (起動時など)。
    """
    buf = getattr(env, "_prev_high_action", None)
    if buf is None or buf.shape != (env.num_envs, action_dim):
        return torch.zeros((env.num_envs, action_dim), device=env.device)
    return buf


def kick_direction_b(
    env: ManagerBasedRLEnv,
    command_name: str = "kick_direction",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """ワールド座標系のキック方向コマンドをロボットの base yaw frame に回転して返す (2D 単位ベクトル)。"""
    robot: Articulation = env.scene[asset_cfg.name]
    kick_dir_w_xy = env.command_manager.get_term(command_name).command  # (N, 2)
    # 3D に拡張 (z=0) してから base yaw frame に回転
    z = torch.zeros_like(kick_dir_w_xy[:, :1])
    kick_dir_w = torch.cat([kick_dir_w_xy, z], dim=1)
    kick_dir_b = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), kick_dir_w)
    return kick_dir_b[:, :2]


def transition_mode(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """`TransitionCommand` の現在モード (0=walk / 1=turn) を (num_envs, 1) の float で返す。

    方策の入力には使わない (obs_groups に含めない) 補助観測。``MultiExpertPPO`` が
    「この env のアクションをどの expert が出すか」を決めるために読む。
    """
    return env.command_manager.get_term(command_name).mode.to(torch.float32).unsqueeze(1)
