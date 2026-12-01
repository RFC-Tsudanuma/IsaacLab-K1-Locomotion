# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reset_ball_in_front_rectangle(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
    forward_range: tuple[float, float] = (0.4, 1.0),
    lateral_range: tuple[float, float] = (-0.5, 0.5),
    ball_radius: float = 0.11,
    incoming_speed_mps: float | None = None,
    moving_probability: float = 0.5,
) -> None:
    """ボールをロボット基準の前方矩形内へ配置し、カリキュラム段階に応じてロボットへ転がす。

    ``forward_range`` と ``lateral_range`` はロボットの yaw 座標系で指定する。
    前方下限は、リセット直後に足とボールが接触しない値にすること。
    ``incoming_speed_mps`` を指定するとカリキュラム段階を無視してその速度で転がす (PLAY 用)。
    ``moving_probability`` は転がすエピソードの割合。
    """
    if incoming_speed_mps is not None and incoming_speed_mps < 0.0:
        raise ValueError(f"incoming_speed_mps must be non-negative: {incoming_speed_mps}")
    if not 0.0 <= moving_probability <= 1.0:
        raise ValueError(f"moving_probability must be in [0, 1]: {moving_probability}")
    if forward_range[0] < 0.0 or forward_range[0] > forward_range[1]:
        raise ValueError(f"不正な forward_range: {forward_range}")
    if lateral_range[0] > lateral_range[1]:
        raise ValueError(f"不正な lateral_range: {lateral_range}")
    if ball_radius <= 0.0:
        raise ValueError(f"ball_radius must be positive: {ball_radius}")

    ball = env.scene[ball_cfg.name]
    robot = env.scene["robot"]
    count = len(env_ids)

    robot_pos_w = robot.data.root_pos_w[env_ids]
    quat = robot.data.root_quat_w[env_ids]
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

    forward = torch.empty(count, device=env.device).uniform_(*forward_range)
    lateral = torch.empty(count, device=env.device).uniform_(*lateral_range)
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)

    state = ball.data.default_root_state[env_ids].clone()
    state[:, 0] = robot_pos_w[:, 0] + forward * cos_yaw - lateral * sin_yaw
    state[:, 1] = robot_pos_w[:, 1] + forward * sin_yaw + lateral * cos_yaw
    state[:, 2] = env.scene.env_origins[env_ids, 2] + ball_radius
    state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
    state[:, 7:] = 0.0

    if incoming_speed_mps is None:
        curriculum = getattr(env, "_win_ball_moving_curriculum", None)
        stage = curriculum["stage"] if curriculum is not None else 0
        speed = 0.2 * stage
    else:
        speed = incoming_speed_mps
        # 終了判定 (require_moving_ball_contact) は stage > 0 を「転がる球」として扱う
        stage = max(1, round(speed / 0.2)) if speed > 0.0 else 0
    if stage > 0 and forward_range[0] <= 0.0:
        raise ValueError("moving-ball spawn requires a positive minimum forward distance")
    if not hasattr(env, "_win_ball_episode_moving_stage"):
        env._win_ball_episode_moving_stage = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    moving = (torch.rand(count, device=env.device) < moving_probability) if stage > 0 else torch.zeros(
        count, dtype=torch.bool, device=env.device
    )
    env._win_ball_episode_moving_stage[env_ids] = moving.long() * stage
    if stage > 0:
        direction_x = -forward / torch.sqrt(forward.square() + lateral.square())
        direction_y = -lateral / torch.sqrt(forward.square() + lateral.square())
        vx = speed * (direction_x * cos_yaw - direction_y * sin_yaw) * moving
        vy = speed * (direction_x * sin_yaw + direction_y * cos_yaw) * moving
        state[:, 7] = vx
        state[:, 8] = vy
        state[:, 10] = -vy / ball_radius
        state[:, 11] = vx / ball_radius

    ball.write_root_state_to_sim(state, env_ids=env_ids)