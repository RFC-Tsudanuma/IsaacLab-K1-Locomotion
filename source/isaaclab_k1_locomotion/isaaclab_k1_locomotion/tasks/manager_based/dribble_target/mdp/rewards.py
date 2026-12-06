# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to define rewards for the learning environment.

The functions can be passed to the :class:`isaaclab.managers.RewardTermCfg` object to
specify the reward function and its parameters.
"""

from __future__ import annotations

import copy
import inspect
import math
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import  yaw_quat, euler_xyz_from_quat, wrap_to_pi
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from .data_logger import send_data_stream
from .observations import ball_vel as get_ball_vel
from .events import get_phase_freq, get_gait_phase, compute_cmd_phase_freq

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def minimum_height(env: ManagerBasedRLEnv, min_height: float = 0.47,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                    sensor_cfg: SceneEntityCfg = None,
                    min_height_high: float | None = None,
                    gate_low_speed: float = 1.5,
                    gate_high_speed: float = 1.8,
                    command_name: str = "base_velocity") -> torch.Tensor:
    """
    minimum heightよりもロボットの高さが低い場合にペナルティを与える報酬関数

    速度ゲート (2026-09-09): ``min_height_high`` を与えると、コマンド速度が
    ``gate_low_speed`` 以下では ``min_height``、``gate_high_speed`` 以上では
    ``min_height_high`` になるよう床を線形に下げる。高速域の大股歩行では両脚支持期に
    CoM が幾何的に沈むため、床を一律に保つと歩幅拡張を直接罰してしまう。
    ``min_height_high=None`` (既定) で従来と同一挙動。
    """
    asset = env.scene[asset_cfg.name]
    if sensor_cfg is not None:  # これはRaycasterである必要あり.roughの場合に使う
        sensor = env.scene[sensor_cfg.name]
        # Adjust the target height using the sensor data
        adjusted_min_height = min_height + torch.mean(sensor.data.ray_hits_w[..., 2], dim=1)
    else:
        # Use the provided target height directly for flat terrain
        adjusted_min_height = min_height
    if min_height_high is not None:
        cmd = env.command_manager.get_command(command_name)
        speed = torch.norm(cmd[:, :2], dim=1)
        frac = ((speed - gate_low_speed) / (gate_high_speed - gate_low_speed)).clamp(0.0, 1.0)
        adjusted_min_height = adjusted_min_height - frac * (min_height - min_height_high)
    # Compute the L2 squared penalty
    # send_data_stream({"current_height": asset.data.root_pos_w[:, 2][0], "rewards": torch.square(asset.data.root_pos_w[:, 2][0] - adjusted_min_height)})
    return torch.where(asset.data.root_pos_w[:, 2] < adjusted_min_height, torch.square(asset.data.root_pos_w[:, 2] - adjusted_min_height), torch.zeros_like(asset.data.root_pos_w[:, 2]))

def feet_distance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_distance: float = 0.15,
) -> torch.Tensor:
    """Penalize when the two feet are closer than ``min_distance`` in the XY plane.

    This prevents the robot from crossing its legs or dragging one foot past the other.

    Args:
        env: The learning environment.
        asset_cfg: Robot asset config. The body_names must contain exactly two foot bodies
            (left first, right second).
        min_distance: Minimum desired lateral separation between feet [m]. Default 0.15 m.

    Returns:
        Per-environment penalty tensor of shape (N,).  Values are >= 0.
    """
    asset = env.scene[asset_cfg.name]
    # foot positions in world frame  [N, 2, 3]
    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    # XY distance between the two feet
    dist = torch.norm(foot_pos[:, 0, :2] - foot_pos[:, 1, :2], dim=-1)  # [N]
    # penalise only when closer than min_distance
    return torch.clamp(min_distance - dist, min=0.0)


def feet_phase(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    stance_ratio: float = 0.55,
    cmd_threshold: float = 0.1,
    low_speed: float = 1.0,
    high_speed: float = 1.8,
    low_freq: float = 1.5,
    high_freq: float = 2.0,
    gate_low_speed: float = 1.2,
    gate_high_speed: float = 1.6,
    gate_high_scale: float = 1.0,
) -> torch.Tensor:
    """Reward based on matching foot contact pattern to a periodic phase oscillator.

    This function encourages a natural alternating bipedal gait by comparing actual
    foot contacts against a desired contact schedule derived from a phase oscillator.

    The two feet are driven in anti-phase (left: phi, right: phi + pi).  A foot is
    expected to be in *stance* (on the ground) when its phase falls in the first
    ``stance_ratio`` of the cycle, and in *swing* (in the air) for the rest.

    The reward is +1 only when *both* feet match their desired contact state simultaneously,
    and 0 otherwise (partial matches give no reward).  When the velocity command is below
    ``cmd_threshold`` (standing still), the desired pattern switches to *both feet in contact*
    so that the agent is actively rewarded for keeping both feet planted instead of lifting
    one to follow the oscillator.  Additionally, while stopped, every lifted foot incurs a
    -1 penalty (片足浮き → -1, 両足浮き → -2) to actively suppress in-place stepping.

    Args:
        env: The learning environment.
        sensor_cfg: Contact sensor configuration (must cover both foot bodies, left first).
        command_name: Name of the velocity command in the command manager.
        stance_ratio: Fraction of the cycle that each foot spends in stance (0–1).
            Default 0.55 (slightly more stance than swing, typical for walking).
        cmd_threshold: Speed below which the robot is considered "stopped" and both feet
            are expected to be in contact.
        low_speed / high_speed / low_freq / high_freq: コマンド速度→歩行周波数の線形
            マッピング (``mdp.events.compute_cmd_phase_freq`` 参照)。phase_obs と揃えること。
        gate_low_speed / gate_high_speed / gate_high_scale: 速度ゲート。線速度コマンドの
            ノルムが ``gate_low_speed`` 以下では報酬を等倍、``gate_high_speed`` で
            ``gate_high_scale`` 倍まで線形減衰させる (それ以上は一定)。厳密な位相遵守は
            高速域の速度追従・加減速と競合するため、位相ロックを中低速に限定して
            「低速の位相安定」と「高速の lin 追従」を両立させる。
            ``gate_high_scale=1.0`` でゲート無効 (従来挙動)。

    Returns:
        Per-environment reward tensor of shape (N,).
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    # Phase angle in [0, 2*pi) for the LEFT foot (コマンド依存周波数の積分位相; obs と共有)
    phase_left = get_gait_phase(env, command_name, low_speed, high_speed, low_freq, high_freq)  # [N]
    # RIGHT foot is half-cycle offset (anti-phase alternating gait)
    phase_right = (phase_left + math.pi) % (2.0 * math.pi)             # [N]

    # Desired contact: True when phase < stance_ratio * 2*pi  (stance phase)
    stance_threshold = 2.0 * math.pi * stance_ratio
    desired_stance_left = phase_left < stance_threshold    # [N]
    desired_stance_right = phase_right < stance_threshold  # [N]
    # Stack: shape [N, 2] — column 0 = left, column 1 = right
    desired_stance = torch.stack([desired_stance_left, desired_stance_right], dim=1)

    # When command speed is small, override desired pattern to "both feet in contact"
    cmd = env.command_manager.get_command(command_name)
    cmd_speed = torch.norm(cmd[:, :3], dim=1)
    is_stopped = (cmd_speed < cmd_threshold).unsqueeze(1)  # [N, 1]
    desired_stance = torch.where(is_stopped, torch.ones_like(desired_stance), desired_stance)

    # Actual contact: True when net contact force exceeds 1 N
    # net_forces_w_history: [N, history, num_bodies, 3]
    actual_contact = (
        contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        .norm(dim=-1)
        .max(dim=1)[0]
        > 1.0
    )  # [N, 2]

    # +1 only when both feet match their desired contact state simultaneously
    reward = torch.all(actual_contact == desired_stance, dim=1).float()  # [N]

    # 停止時に足が浮いていたら、浮いている足の数に比例した負報酬を加える
    # (両足接地: 0, 片足浮き: -1, 両足浮き: -2 が reward に加算される)
    is_stopped_flat = is_stopped.squeeze(1)
    num_lifted = (~actual_contact).sum(dim=1).float()  # [N], in {0, 1, 2}
    stopped_penalty = torch.where(
        is_stopped_flat, -num_lifted, torch.zeros_like(num_lifted)
    )
    reward = reward + stopped_penalty

    # 速度ゲート: 中低速では位相遵守をフルに要求し、高速域では減衰させる。
    # (停止時 lin_speed≈0 は gate_low_speed 以下なので停止ペナルティは等倍のまま)
    if gate_high_scale != 1.0:
        lin_speed = torch.norm(cmd[:, :2], dim=1)
        frac = ((lin_speed - gate_low_speed) / (gate_high_speed - gate_low_speed)).clamp(0.0, 1.0)
        reward = reward * (1.0 + (gate_high_scale - 1.0) * frac)

    return reward

def track_lin_vel_xy_discrete_exp(
    env,
    std: float,
    command_name: str,
    stop_std: float = 0.1,
    stop_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    
    cmd = env.command_manager.get_command(command_name)[:, :2]
    actual = vel_yaw[:, :2]
    
    error = torch.sum(torch.square(cmd - actual), dim=1)
    is_zero = cmd.norm(dim=-1) < stop_threshold

    reward_moving = torch.exp(-error / std ** 2)
    reward_stop = torch.exp(-actual.norm(dim=-1) ** 2 / stop_std ** 2)

    return torch.where(is_zero, reward_stop, reward_moving)


def track_ang_vel_z_discrete_exp(
    env,
    command_name: str,
    std: float,
    stop_std: float = 0.1,
    stop_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    
    cmd = env.command_manager.get_command(command_name)[:, 2]
    actual = asset.data.root_ang_vel_w[:, 2]
    
    error = torch.square(cmd - actual)
    is_zero = cmd.abs() < stop_threshold

    reward_moving = torch.exp(-error / std ** 2)
    reward_stop = torch.exp(-actual ** 2 / stop_std ** 2)

    return torch.where(is_zero, reward_stop, reward_moving)

def joint_mirror_symmetry(
        env,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        """左右の股関節・膝角度が鏡像対称になるほど高報酬。
        
        対称ペア:
        Left_Hip_Pitch  ↔  Right_Hip_Pitch  (同符号)
        Left_Hip_Roll   ↔  Right_Hip_Roll   (逆符号)
        Left_Hip_Yaw    ↔  Right_Hip_Yaw    (逆符号)
        Left_Knee_Pitch ↔  Right_Knee_Pitch (同符号)
        """
        asset = env.scene[asset_cfg.name]
        joint_pos = asset.data.joint_pos

        def get_joint(name):
            idx = asset.find_joints(name)[0][0]
            return joint_pos[:, idx]

        l_hip_pitch  = get_joint("Left_Hip_Pitch")
        r_hip_pitch  = get_joint("Right_Hip_Pitch")
        l_hip_roll   = get_joint("Left_Hip_Roll")
        r_hip_roll   = get_joint("Right_Hip_Roll")
        l_hip_yaw    = get_joint("Left_Hip_Yaw")
        r_hip_yaw    = get_joint("Right_Hip_Yaw")
        l_knee       = get_joint("Left_Knee_Pitch")
        r_knee       = get_joint("Right_Knee_Pitch")

        # 同符号ペア: 差が0に近いほど対称
        # 逆符号ペア: 和が0に近いほど対称
        error = (
            torch.square(l_hip_pitch - r_hip_pitch) +
            torch.square(l_hip_roll  + r_hip_roll)  +
            torch.square(l_hip_yaw   + r_hip_yaw)   +
            torch.square(l_knee      - r_knee)
        )

        return torch.exp(-error / 0.1)

def get_feet_offset(env: ManagerBasedRLEnv, feet_distance_ref = 0.3) -> torch.Tensor:
    """Get the offset between left and right foot in the robot frame.

    This function computes the offset between the left and right foot positions in the robot frame.
    """
    asset = env.scene["robot"]
    _,_,base_yaw = euler_xyz_from_quat(asset.data.root_quat_w)
    feet_x_offset = (
        torch.cos(base_yaw) * (asset.data.body_pos_w[:, asset.find_bodies("left_foot_link")[0][0], 0] - asset.data.body_pos_w[:, asset.find_bodies("right_foot_link")[0][0], 0])
         - torch.sin(base_yaw) * (asset.data.body_pos_w[:, asset.find_bodies("left_foot_link")[0][0], 1] - asset.data.body_pos_w[:, asset.find_bodies("right_foot_link")[0][0], 1])
    )
    feet_y_offset = (
        -torch.sin(base_yaw) * (asset.data.body_pos_w[:, asset.find_bodies("left_foot_link")[0][0], 0] - asset.data.body_pos_w[:, asset.find_bodies("right_foot_link")[0][0], 0])
         + torch.cos(base_yaw) * (asset.data.body_pos_w[:, asset.find_bodies("left_foot_link")[0][0], 1] - asset.data.body_pos_w[:, asset.find_bodies("right_foot_link")[0][0], 1])
    )

    feet_y_offset = feet_y_offset - feet_distance_ref
    return feet_x_offset, feet_y_offset

def feet_close_penalty(env: ManagerBasedRLEnv, feet_distance_threshold = 0.15) -> torch.Tensor:
    """Penalize feet being too close.

    This function penalizes the agent for having its feet too close together. The reward is computed as the
    distance between the feet positions.
    """
    _, feet_y_offset = get_feet_offset(env, 0.0) # そのままの値が欲しいのでrefは0にする

    return (feet_y_offset < feet_distance_threshold).float()


def feet_parallel_to_ground(env: ManagerBasedRLEnv,
                            sigma: float = 0.3,
                            enable_potential: bool = True,
                            discount_factor: float = 0.99,
                            gate_behind_com: bool = True,
                            gate_low_speed: float | None = None,
                            gate_high_speed: float = 1.8,
                            gate_high_scale: float = 0.5,
                            command_name: str = "base_velocity") -> torch.Tensor:
    """Reward feet being parallel to the ground.

    This function rewards the agent for keeping its feet parallel to the ground.
    The reward is computed based on the pitch and roll angles of the feet.
    When the feet are perfectly parallel to the ground, pitch and roll should be close to zero.

    Args:
        env: Environment instance
        sigma: Exponential kernel width parameter (default: 0.3)
        gate_behind_com: True のとき、全身重心 (CoM) より後ろ (base yaw frame の -x 側)
            にある足を誤差計算から除外する。蹴り出し (toe-off) 中の後ろ足はつま先立ちに
            なるのが自然な歩容であり、そこに水平化圧を掛けると蹴り出しを阻害するため。

    Returns:
        torch.Tensor: Reward value for each environment
    """
    asset = env.scene["robot"]

    # Get foot body indices
    left_foot_idx = asset.find_bodies("left_foot_link")[0][0]
    right_foot_idx = asset.find_bodies("right_foot_link")[0][0]

    # Get foot orientations (quaternions) in world frame
    left_foot_quat = asset.data.body_quat_w[:, left_foot_idx, :]
    right_foot_quat = asset.data.body_quat_w[:, right_foot_idx, :]

    # Convert quaternions to euler angles (roll, pitch, yaw)
    left_roll, left_pitch, _ = euler_xyz_from_quat(left_foot_quat)
    right_roll, right_pitch, _ = euler_xyz_from_quat(right_foot_quat)
    left_roll = wrap_to_pi(left_roll)
    right_roll = wrap_to_pi(right_roll)
    left_pitch = wrap_to_pi(left_pitch)
    right_pitch = wrap_to_pi(right_pitch)

    # Compute squared errors for pitch and roll
    # When feet are parallel to ground, both pitch and roll should be ~0
    left_foot_error = torch.square(left_pitch) + torch.square(left_roll)
    right_foot_error = torch.square(right_pitch) + torch.square(right_roll)

    if gate_behind_com:
        # 全身重心 (質量加重平均) の world xy
        m = asset.data.default_mass.to(env.device)               # (E, B)
        pc = asset.data.body_com_pos_w                            # (E, B, 3)
        com_xy = (m.unsqueeze(-1) * pc[..., :2]).sum(dim=1) / m.sum(dim=1, keepdim=True)  # (E, 2)
        # 足 → CoM のオフセットを base yaw frame の前後方向 (+x) に射影
        _, _, base_yaw = euler_xyz_from_quat(asset.data.root_quat_w)
        cos_y, sin_y = torch.cos(base_yaw), torch.sin(base_yaw)
        left_off = asset.data.body_pos_w[:, left_foot_idx, :2] - com_xy    # (E, 2)
        right_off = asset.data.body_pos_w[:, right_foot_idx, :2] - com_xy  # (E, 2)
        left_fwd = cos_y * left_off[:, 0] + sin_y * left_off[:, 1]    # 前後成分 [m]
        right_fwd = cos_y * right_off[:, 0] + sin_y * right_off[:, 1]
        # CoM より後ろ (前後成分 < 0) の足は水平化誤差から除外する
        left_foot_error = torch.where(left_fwd < 0.0, torch.zeros_like(left_foot_error), left_foot_error)
        right_foot_error = torch.where(right_fwd < 0.0, torch.zeros_like(right_foot_error), right_foot_error)

    # Total error for both feet
    total_error = left_foot_error + right_foot_error

    current_potential = torch.exp(-total_error / sigma)

    # 速度ゲート (2026-09-09): 高速コマンド域では水平化圧を減衰させ、大股の蹴り出し・
    # 着地のつま先角度を許容する。gate_low_speed=None (既定) で従来と同一挙動。
    # ポテンシャル自体をスケールするので shaping (下記) とも整合する。
    if gate_low_speed is not None:
        cmd = env.command_manager.get_command(command_name)
        speed = torch.norm(cmd[:, :2], dim=1)
        frac = ((speed - gate_low_speed) / (gate_high_speed - gate_low_speed)).clamp(0.0, 1.0)
        current_potential = current_potential * (1.0 + (gate_high_scale - 1.0) * frac)

    if enable_potential:
        buffer_key = "feet_parallel_to_ground_potential_prev"
        if not hasattr(env, "_custom_buffers"):
            env._custom_buffers = {}
        if buffer_key not in env._custom_buffers:
            env._custom_buffers[buffer_key] = current_potential.clone()
        prev_potential = env._custom_buffers[buffer_key]
        shaped_reward = discount_factor * current_potential - prev_potential
        reset_mask = env.reset_buf > 0
        shaped_reward = torch.where(reset_mask, torch.zeros_like(shaped_reward), shaped_reward)
        env._custom_buffers[buffer_key] = current_potential.clone()
    else:
        shaped_reward = current_potential

    return shaped_reward

def both_feet_not_in_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize when both feet are not in contact with the ground.

    This function penalizes the agent when both feet are not in contact with the ground.
    The reward is computed based on the contact forces of the feet. If both feet have low contact force, a penalty is applied.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    # net_forces_w_history: [N, history, num_bodies, 3]
    foot_contact_forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1)  # [N, history, 2]
    foot_in_contact = foot_contact_forces > 1.0  # Consider in contact if force > 1 N
    both_feet_not_in_contact = ~(foot_in_contact[:, -1, 0] | foot_in_contact[:, -1, 1])  # Check last timestep for both feet

    return both_feet_not_in_contact.float() * -1.0  # Penalty of -1 when both feet are not in contact

def foot_clearance_ji(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_clearance: float = 0.10,
    phase_freq: float = 1.5,
    stance_ratio: float = 0.55,
    cmd_threshold: float = 0.1,
    sigma: float = 0.03,
) -> torch.Tensor:
    """遊脚にのみ高さ追従報酬を与える関数

    遊脚判定は ``feet_phase`` と同じ規約（位相オシレータの desired stance、
    コマンド速度が ``cmd_threshold`` 未満の時は両足 stance 扱い）。
    """
    asset = env.scene["robot"]

    left_foot_idx = asset.find_bodies("left_foot_link")[0][0]
    right_foot_idx = asset.find_bodies("right_foot_link")[0][0]

    right_foot_height_err = torch.exp(-torch.square(target_clearance - asset.data.body_pos_w[:, right_foot_idx, 2]) / (sigma **2))
    left_foot_height_err = torch.exp(-torch.square(target_clearance - asset.data.body_pos_w[:, left_foot_idx, 2]) / (sigma **2))

    # feet_phase と同一の desired-stance 判定
    t = env.episode_length_buf * env.step_dt
    phase_left = (2.0 * math.pi * phase_freq * t) % (2.0 * math.pi)
    phase_right = (phase_left + math.pi) % (2.0 * math.pi)
    stance_threshold = 2.0 * math.pi * stance_ratio
    desired_stance_left = phase_left < stance_threshold
    desired_stance_right = phase_right < stance_threshold

    cmd_speed = torch.norm(env.command_manager.get_command(command_name)[:, :3], dim=1)
    is_stopped = cmd_speed < cmd_threshold
    desired_stance_left = desired_stance_left | is_stopped
    desired_stance_right = desired_stance_right | is_stopped

    swing_left = (~desired_stance_left).float()
    swing_right = (~desired_stance_right).float()

    return right_foot_height_err * swing_right + left_foot_height_err * swing_left

def foot_clearance_ji_pen(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_clearance: float = 0.10,
    phase_freq: float = 1.5,
    stance_ratio: float = 0.55,
    cmd_threshold: float = 0.1,
    sigma: float = 0.03,
) -> torch.Tensor:
    """遊脚にのみ高さ追従報酬を与える関数

    遊脚判定は ``feet_phase`` と同じ規約（位相オシレータの desired stance、
    コマンド速度が ``cmd_threshold`` 未満の時は両足 stance 扱い）。
    """
    asset = env.scene["robot"]

    left_foot_idx = asset.find_bodies("left_foot_link")[0][0]
    right_foot_idx = asset.find_bodies("right_foot_link")[0][0]

    right_foot_vel = torch.norm(asset.data.body_lin_vel_w[:, right_foot_idx, :2], dim=1)    # xy速度が速いほどペナルティを大きくする
    left_foot_vel =  torch.norm(asset.data.body_lin_vel_w[:, left_foot_idx, :2], dim=1)
    right_foot_height_err = right_foot_vel * torch.square(target_clearance - asset.data.body_pos_w[:, right_foot_idx, 2])
    left_foot_height_err = left_foot_vel * torch.square(target_clearance - asset.data.body_pos_w[:, left_foot_idx, 2])

    # feet_phase と同一の desired-stance 判定
    t = env.episode_length_buf * env.step_dt
    pf = get_phase_freq(env, phase_freq)
    phase_left = (2.0 * math.pi * pf * t) % (2.0 * math.pi)
    phase_right = (phase_left + math.pi) % (2.0 * math.pi)
    stance_threshold = 2.0 * math.pi * stance_ratio
    desired_stance_left = phase_left < stance_threshold
    desired_stance_right = phase_right < stance_threshold

    cmd_speed = torch.norm(env.command_manager.get_command(command_name)[:, :3], dim=1)
    is_stopped = cmd_speed < cmd_threshold
    desired_stance_left = desired_stance_left | is_stopped
    desired_stance_right = desired_stance_right | is_stopped

    swing_left = (~desired_stance_left).float()
    swing_right = (~desired_stance_right).float()

    return -(right_foot_height_err * swing_right + left_foot_height_err * swing_left)

def _expected_foot_height_bezier(phi: torch.Tensor, swing_height: float, stance_ratio: float = 0.5) -> torch.Tensor:
    """Expected foot height from gait phase using a cubic Bézier profile.

    Args:
        phi: Gait phase in [-pi, pi].
        swing_height: Peak foot height during swing [m].
        stance_ratio: Fraction of the cycle spent in stance (foot on ground).
                      e.g. 0.6 means 60% stance, 40% swing.
    """

    def cubic_bezier_interpolation(y_start: torch.Tensor, y_end: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        y_diff = y_end - y_start
        bezier = x**3 + 3 * (x**2 * (1 - x))
        return y_start + y_diff * bezier

    x = (phi + torch.pi) / (2 * torch.pi)  # x ∈ [0, 1]

    # Normalize to swing phase: t ∈ [0, 1] only during swing; clamped to 0 during stance
    t = torch.clamp((x - stance_ratio) / (1.0 - stance_ratio), 0.0, 1.0)

    up   = cubic_bezier_interpolation(torch.zeros_like(t), torch.full_like(t, swing_height), 2 * t)
    down = cubic_bezier_interpolation(torch.full_like(t, swing_height), torch.zeros_like(t), 2 * t - 1)
    profile = torch.where(t <= 0.5, up, down)

    return torch.where(x <= stance_ratio, torch.zeros_like(x), profile)

def feet_height_bezier(env: ManagerBasedRLEnv, 
                        swing_height: float = 0.09, 
                        sigma: float = 0.008, 
                        phase_freq: float = 1.5,
                        stance_ratio: float = 0.55,
                        ground_height: float = 0.02) -> torch.Tensor:
    asset = env.scene["robot"]

    # Get foot body indices
    left_foot_idx = asset.find_bodies("left_foot_link")[0][0]
    right_foot_idx = asset.find_bodies("right_foot_link")[0][0]

    # Compute foot heights
    right_foot_height = asset.data.body_pos_w[:, right_foot_idx, 2]
    left_foot_height = asset.data.body_pos_w[:, left_foot_idx, 2]

    # Current time within the episode for each environment  [N]
    t = env.episode_length_buf * env.step_dt

    # Phase angle in [0, 2*pi) for the LEFT foot
    phase_left = (2.0 * math.pi * phase_freq * t) % (2.0 * math.pi)   # [N]
    # RIGHT foot is half-cycle offset (anti-phase alternating gait)
    phase_right = (phase_left + math.pi) % (2.0 * math.pi)             # [N]

    rz_left = _expected_foot_height_bezier(phase_left, swing_height, stance_ratio)
    rz_right = _expected_foot_height_bezier(phase_right, swing_height, stance_ratio)

    # 歩行コマンドが非常に小さい時は目標高さは0にする（足を上げない歩行も許容する）
    command_vel = env.command_manager.get_command("base_velocity")[:, :3]
    command_speed = torch.norm(command_vel, dim=1)
    rz_left = torch.where(command_speed > 0.1, rz_left, torch.zeros_like(rz_left))
    rz_right = torch.where(command_speed > 0.1, rz_right, torch.zeros_like(rz_right))
    rz_left = torch.clamp(rz_left, min=ground_height)
    rz_right = torch.clamp(rz_right, min=ground_height)

    # Calculate height tracking errors
    error_left = torch.square(left_foot_height - rz_left)
    error_right = torch.square(right_foot_height - rz_right)

    # Combine errors and apply exponential reward
    total_error = error_left + error_right
    return torch.exp(-total_error / sigma)

def feet_slide_deadband(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    v_thresh: float = 0.15,
) -> torch.Tensor:
    """接地中の足の xy 速度のうち ``v_thresh`` を超えた分だけを罰する feet_slide 変種 (2026-08-31)。

    素の feet_slide は接地中の足速度を一律に罰するため、着地・蹴り出し・足裏ロールに
    伴う自然な足の動きにも課金され、「足を素早く離す = 接地を短くする」圧になって
    歩幅の伸びを妨げる (ユーザー観察: 他の K1 歩行は一歩が大きく接地時間が長い)。
    閾値以下を無罰にすることで、長い接地の大股歩行を許しつつスケーティングのみを罰する。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = (
        contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    )
    asset = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    excess = (body_vel.norm(dim=-1) - v_thresh).clamp(min=0.0)
    return torch.sum(excess * contacts, dim=1)


def feet_stride_length(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigma: float = 0.08,
    gate_low_speed: float = 0.6,
    gate_high_speed: float = 1.0,
    low_speed: float = 1.0,
    high_speed: float = 1.8,
    low_freq: float = 1.5,
    high_freq: float = 2.0,
) -> torch.Tensor:
    """コマンド速度と歩行周波数から決まる目標歩幅に追従するほど高い報酬 (2026-08-25 改修)。

    周期 (ケイデンス) を固定したまま速度を上げるには歩幅を伸ばすしかないので、
    1 歩あたりの目標歩幅を
        L = ||v_cmd_xy|| / (2 f(cmd))
    とする (半周期で 1 歩進む)。左右足の相対位置 (base yaw frame) をコマンド方向の
    単位ベクトルに射影した ``gap`` を、位相に応じた目標値
        target_gap(φ_L) = L * cos(φ_L)
    と比較し exp(-error² / σ²) で報酬化する (φ_L=0 で左足着地=左が最前方、π で右足着地。
    feet_phase の stance 規約と整合)。

    位相と周波数は obs / feet_phase と同じ積分アキュムレータ
    (``mdp.events.get_gait_phase`` / ``compute_cmd_phase_freq``) を使うので、
    low_speed..high_freq の 4 パラメータは他 3 箇所と同じ値を渡すこと。

    低速では目標歩幅が自然に満たされるため、コマンド速度 ``gate_low_speed`` 以下で 0、
    ``gate_high_speed`` で 1 になる線形ゲートを掛け、低速歩容を荒らさないようにする
    (停止時もゲート 0)。

    Args:
        env: 学習環境
        command_name: 速度コマンド名
        sigma: 指数報酬のスケール [m]
        gate_low_speed / gate_high_speed: 速度ゲートの立ち上がり区間 [m/s]
        low_speed / high_speed / low_freq / high_freq: コマンド速度→歩行周波数マッピング
    """
    asset = env.scene["robot"]

    left_foot_idx = asset.find_bodies("left_foot_link")[0][0]
    right_foot_idx = asset.find_bodies("right_foot_link")[0][0]

    base_pos_w = asset.data.root_pos_w[:, :3]
    base_quat_yaw = yaw_quat(asset.data.root_quat_w)
    foot_rel_left = quat_apply_inverse(
        base_quat_yaw, asset.data.body_pos_w[:, left_foot_idx, :3] - base_pos_w
    )
    foot_rel_right = quat_apply_inverse(
        base_quat_yaw, asset.data.body_pos_w[:, right_foot_idx, :3] - base_pos_w
    )

    cmd = env.command_manager.get_command(command_name)
    cmd_xy = cmd[:, :2]
    speed = torch.norm(cmd_xy, dim=1)
    cmd_dir = cmd_xy / speed.clamp(min=1e-6).unsqueeze(1)
    gap = ((foot_rel_left[:, :2] - foot_rel_right[:, :2]) * cmd_dir).sum(dim=1)

    freq = compute_cmd_phase_freq(env, command_name, low_speed, high_speed, low_freq, high_freq)
    L = speed / (2.0 * freq)
    phase_left = get_gait_phase(env, command_name, low_speed, high_speed, low_freq, high_freq)
    target_gap = L * torch.cos(phase_left)

    reward = torch.exp(-torch.square(gap - target_gap) / (sigma ** 2))
    gate = ((speed - gate_low_speed) / (gate_high_speed - gate_low_speed)).clamp(0.0, 1.0)
    return reward * gate

# ボールの速度方向がコマンド(目標位置)へ向く方向とどの程度一致するかを [0,1] で返す。
# ボールが (ほぼ) 停止している間は 0 になるよう速度でゲートする。
def ball_command_tracking(env: ManagerBasedRLEnv, command_name: str = "target_pos",
                          speed_gate: float = 0.3,
                          asset_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball")) -> torch.Tensor:
    # Why world-frame: get_command() の戻り値はロボット base frame の目標位置オフセットなので、
    # world frame の ball_vel と直接コサイン類似度を取ると frame が合わない。
    # ball の現在位置から目標位置への方向 (world) と ball_vel (world) を比較する。
    ball = env.scene[asset_cfg.name]
    ball_pos_w = ball.data.root_pos_w[:, :2]
    ball_vel_w = ball.data.root_com_vel_w[:, :2]

    target_pos_w = env.command_manager.get_term(command_name).pos_command_w[:, :2]
    desired_dir_w = target_pos_w - ball_pos_w

    cos_sim = torch.nn.functional.cosine_similarity(ball_vel_w, desired_dir_w, dim=1, eps=1e-6)
    alignment = (cos_sim + 1.0) / 2.0  # [-1,1] -> [0,1]

    # 速度ゲート: speed_gate [m/s] 未満では reward を線形に減衰させ、停止時は 0 にする
    ball_speed = torch.norm(ball_vel_w, dim=1)
    speed_factor = torch.clamp(ball_speed / speed_gate, 0.0, 1.0)
    return alignment * speed_factor

def ball_speed(env: ManagerBasedRLEnv, max_speed: float = 6.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball")) -> torch.Tensor:
    ball_vel = get_ball_vel(env)
    speed = torch.norm(ball_vel, dim=1)
    return torch.clamp(speed / max_speed, 0.0, 1.0)

# ボール速度の目標方向成分 (内積) を [0, max_speed] -> [0,1] に正規化して返す。
# Why: ball_speed と ball_command_tracking を別々に与えると「速いが方向無視」 or
# 「方向は正しいが遅い」の局所解に陥るため、両者を一本化する。
def ball_velocity_toward_target(
    env: ManagerBasedRLEnv,
    command_name: str = "target_pos",
    max_speed: float = 6.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    ball = env.scene[asset_cfg.name]
    ball_pos_w = ball.data.root_pos_w[:, :2]
    ball_vel_w = ball.data.root_com_vel_w[:, :2]

    target_pos_w = env.command_manager.get_term(command_name).pos_command_w[:, :2]
    desired_dir_w = target_pos_w - ball_pos_w
    desired_unit = desired_dir_w / (torch.norm(desired_dir_w, dim=1, keepdim=True) + 1e-6)

    v_along = (ball_vel_w * desired_unit).sum(dim=1)
    v_along = torch.clamp(v_along, min=0.0)
    return torch.clamp(v_along / max_speed, 0.0, 1.0)

# ボールの飛距離に応じて報酬を与える。14mで最大1.0
def ball_distance(env: ManagerBasedRLEnv, max_distance: float = 14.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball")) -> torch.Tensor:
    ball_vel = get_ball_vel(env) # 積分してる事になったのでこちらの方が正しく距離である。
    ball_distance = torch.norm(ball_vel,dim=1,p=2) #l2ノルム計算してボールの距離を出す
    return torch.clamp(ball_distance / max_distance, 0.0, 1.0)


def ball_velocity_along_kick(
    env: ManagerBasedRLEnv,
    command_name: str = "kick_direction",
    speed_gate: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ボールのワールド座標 xy 速度の「方向」がコマンドのキック方向 (ワールド) と
    どれだけ揃っているかだけを評価する。速度の大きさは見ない。

    ``kick_direction`` コマンドは既に単位ベクトルを返す。ボール速度方向との
    コサイン類似度 [-1, 1] を **そのまま** 返す (対称評価)。速度の大きさ自体は
    別途 ``ball_speed`` 報酬で評価する。

    Why 対称: [0, 1] にマップすると逆方向 (cos=-1) が「報酬ゼロ」になり罰せられず、
    無方向に報酬を出す ``ball_speed`` と組み合わさると「方向を無視してとにかく蹴る」
    局所解に落ちる。生の cos を使えば逆方向は負の報酬となり、目標と反対に蹴る挙動を
    積極的にペナルティ化できる。

    ただし停止時 (速度 ~0) に報酬が残ると悪影響なので、`speed_gate` [m/s] 未満では
    線形に減衰させて停止時は 0 にする。`speed_gate` を小さく取ることで、動き出せば
    すぐにゲートが 1 に飽和し「方向のみ」の評価という性質は保たれる。
    """
    ball = env.scene[asset_cfg.name]
    ball_vel_w = ball.data.root_com_vel_w[:, :2]
    kick_dir_w = env.command_manager.get_term(command_name).command  # (N, 2)
    cos_sim = torch.nn.functional.cosine_similarity(ball_vel_w, kick_dir_w, dim=1, eps=1e-6)

    ball_speed = torch.norm(ball_vel_w, dim=1)
    speed_factor = torch.clamp(ball_speed / speed_gate, 0.0, 1.0)
    return cos_sim * speed_factor


def ball_speed(
    env: ManagerBasedRLEnv,
    max_speed: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ボールのワールド座標 xy 速度のノルムを `max_speed` で割って [0, 1] にクランプ。"""
    ball = env.scene[asset_cfg.name]
    ball_vel_w = ball.data.root_com_vel_w[:, :2]
    speed = torch.norm(ball_vel_w, dim=1)
    return torch.clamp(speed / max_speed, 0.0, 1.0)


def ball_speed_along_kick(
    env: ManagerBasedRLEnv,
    command_name: str = "kick_direction",
    max_speed: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ボール速度の「キック方向 (ワールド単位ベクトル) への射影成分」を [0, 1] に正規化して返す。

    ``v_along = dot(ball_vel_w, kick_dir_w)`` を ``max_speed`` で割り、負 (逆方向) は 0 に
    クランプする。方向に依らず大きさだけを見る :func:`ball_speed` と違い、「速く **かつ
    正しい方向に**」蹴ったときだけ報酬が出るので、方向を無視してとにかく蹴る局所解を
    資金提供しない。:func:`ball_velocity_along_kick` (cos のみ・大きさ無視) と組み合わせると
    「方向精度」と「速度の大きさ」を両取りできる。
    """
    ball = env.scene[asset_cfg.name]
    ball_vel_w = ball.data.root_com_vel_w[:, :2]
    kick_dir_w = env.command_manager.get_term(command_name).command  # (N, 2) 単位ベクトル
    v_along = (ball_vel_w * kick_dir_w).sum(dim=1)
    v_along = torch.clamp(v_along, min=0.0)
    return torch.clamp(v_along / max_speed, 0.0, 1.0)


def _approach_target_w(
    env: ManagerBasedRLEnv,
    ball_pos_w: torch.Tensor,
    command_name: str | None,
    behind_offset: float,
) -> torch.Tensor:
    """接近報酬のターゲット点 (ワールド xy) を返す。

    ``command_name`` が None または ``behind_offset`` が 0 ならボール中心をそのまま返す。
    指定された場合は「キック方向から見てボールの後ろ側」に ``behind_offset`` [m] ずらした
    staging 地点 ``p = ball_pos - kick_dir * behind_offset`` を返す。ここを目標に接近させると
    「ボールに寄る」と「正しい側 (裏) に回り込む」が一本化され、最短直線接近と裏取りの
    対立が消える。
    """
    if command_name is None or behind_offset == 0.0:
        return ball_pos_w
    kick_dir_w = env.command_manager.get_term(command_name).command  # (N, 2) 単位ベクトル
    return ball_pos_w - kick_dir_w * behind_offset


def base_ang_acc_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """base (Trunk) の角加速度の L2 二乗をペナルティとして返す (weight < 0 で使う)。

    頭部は Trunk に剛結合されているため、頭の振動 = Trunk の回転ジッタ × レバーアーム。
    角速度ペナルティ (ang_vel_xy_l2) はゆっくりした揺れを抑えるが、高周波の
    カタカタしたジッタは「速度は小さいが加速度が大きい」ため取りこぼす。
    角加速度を直接罰することで頭部の振動を抑える。

    物理エンジンの生の加速度はスパイクを含むため、角速度の有限差分で計算し、
    リセット直後は無効化する (com_jerk_l2 と同じパターン)。
    """
    robot = env.scene[asset_cfg.name]
    ang_vel = robot.data.root_ang_vel_b  # (N, 3)
    if not hasattr(env, "_prev_root_ang_vel_b") or env._prev_root_ang_vel_b.shape != ang_vel.shape:
        env._prev_root_ang_vel_b = ang_vel.clone()
    prev = env._prev_root_ang_vel_b
    dt = env.step_dt
    ang_acc = (ang_vel - prev) / max(dt, 1e-6)
    env._prev_root_ang_vel_b = ang_vel.clone()
    penalty = torch.sum(torch.square(ang_acc), dim=1)
    fresh = env.episode_length_buf < 2
    return torch.where(fresh, torch.zeros_like(penalty), penalty)


def com_jerk_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """ロボットの root body COM の線加速度の jerk (時間微分) の L2 二乗をペナルティとして返す。

    jerk_t ≈ (acc_t - acc_{t-1}) / dt
    前ステップの加速度は `env._prev_com_lin_acc_w` に保持する
    (`action_smoothness_l2` と同じパターン)。エピソードリセット直後は
    勾配を 0 にしたいので、`episode_length_buf` が小さいときはペナルティを 0 にする。
    """
    robot = env.scene[asset_cfg.name]
    # body_com_lin_acc_w: (N, num_bodies, 3) ; 0番目が root body
    acc = robot.data.body_com_lin_acc_w[:, 0, :]  # (N, 3)
    if not hasattr(env, "_prev_com_lin_acc_w") or env._prev_com_lin_acc_w.shape != acc.shape:
        env._prev_com_lin_acc_w = acc.clone()
    prev_acc = env._prev_com_lin_acc_w
    dt = env.step_dt
    jerk = (acc - prev_acc) / max(dt, 1e-6)
    env._prev_com_lin_acc_w = acc.clone()
    penalty = torch.sum(torch.square(jerk), dim=1)
    # リセット直後 (前回 acc が前エピソードのもの) は無効化
    fresh = env.episode_length_buf < 2
    return torch.where(fresh, torch.zeros_like(penalty), penalty)


def robot_velocity_toward_ball(
    env: ManagerBasedRLEnv,
    max_speed: float = 1.0,
    min_distance: float = 0.05,
    command_name: str | None = None,
    behind_offset: float = 0.0,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ロボットが接近ターゲットに向かって進んでいる成分を [0, 1] で返す shaping 報酬。

    ワールド xy で、ロボット→ターゲット方向の単位ベクトルにロボットの線速度を射影する。
    ターゲットに十分近づいたとき (`min_distance` 未満) は方向が定義しにくいので 0 を返す。

    ``command_name`` / ``behind_offset`` を指定すると、ターゲットがボール中心ではなく
    「キック方向から見てボールの後ろ側」に ``behind_offset`` [m] ずらした staging 地点になる。
    こうすると「ボールに寄る」と「正しい側へ回り込む」が同じ勾配になり、最短直線接近で
    間違った方向に蹴ってしまう挙動を抑えられる。
    """
    robot = env.scene[robot_cfg.name]
    ball = env.scene[ball_cfg.name]
    target = _approach_target_w(env, ball.data.root_pos_w[:, :2], command_name, behind_offset)
    to_target = target - robot.data.root_pos_w[:, :2]
    dist = torch.norm(to_target, dim=1, keepdim=True)
    direction = to_target / (dist + 1e-6)
    robot_vel_w = robot.data.root_lin_vel_w[:, :2]
    v_along = (robot_vel_w * direction).sum(dim=1)
    v_along = torch.clamp(v_along, min=0.0)
    reward = torch.clamp(v_along / max_speed, 0.0, 1.0)
    # ターゲットに十分近づいたら shaping 不要にする。
    near = (dist.squeeze(-1) < min_distance)
    reward = torch.where(near, torch.zeros_like(reward), reward)
    return reward


def approach_ball_progress(
    env: ManagerBasedRLEnv,
    command_name: str | None = None,
    behind_offset: float = 0.0,
    max_progress_per_step: float | None = 0.1,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ロボット→接近ターゲット距離の 1 ステップ減少量 (m) を返すポテンシャル形式の接近報酬。

    ``progress = dist_{t-1} - dist_t``。近づくと正、離れると負、止まると 0。
    速度を直接見る :func:`robot_velocity_toward_ball` (上限クランプ・近接で 0) と違い、
    上限がなく常時密な勾配がかかるため「動かない」局所解に陥りにくい。

    ``command_name`` / ``behind_offset`` を指定すると、ターゲットがボール中心ではなく
    「キック方向の後ろ側」に ``behind_offset`` [m] ずらした staging 地点になる。
    ポテンシャル差なのでエピソード総和は ``dist_0 - dist_final`` に telescope する。

    リセット直後 (``episode_length_buf < 2``) は距離が不連続に飛ぶので 0 を返す。
    staging 地点はキック方向に依存して動くので、キック方向の再サンプリング時に
    ターゲットが最大 ``2*behind_offset`` 飛び、その 1 ステップだけ偽の巨大 progress が
    乗る。``max_progress_per_step`` (既定 0.1m) で |progress| をクランプしてこのスパイクを
    潰す。1 ステップの物理的な距離変化は高々 ``robot_speed * dt`` (~0.04m) なので、
    0.1m クランプは通常移動には影響しない。``None`` でクランプ無効。
    """
    robot = env.scene[robot_cfg.name]
    ball = env.scene[ball_cfg.name]
    target = _approach_target_w(env, ball.data.root_pos_w[:, :2], command_name, behind_offset)
    to_target = target - robot.data.root_pos_w[:, :2]
    dist = torch.norm(to_target, dim=1)
    prev = getattr(env, "_prev_ball_distance", None)
    if prev is None or prev.shape != dist.shape:
        env._prev_ball_distance = dist.clone()
        return torch.zeros_like(dist)
    progress = prev - dist
    env._prev_ball_distance = dist.clone()
    if max_progress_per_step is not None:
        progress = torch.clamp(progress, -max_progress_per_step, max_progress_per_step)
    fresh = env.episode_length_buf < 2
    return torch.where(fresh, torch.zeros_like(progress), progress)


def robot_facing_ball(
    env: ManagerBasedRLEnv,
    min_distance: float = 0.05,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ロボットの Trunk 正面 (base +x) がボール方向を向いているほど大きい [0, 1] の報酬。

    ボール位置をロボットの base yaw frame に変換し、xy 単位ベクトルの x 成分
    (= cos(θ), θ は Trunk 正面とボール方向の角度) を返す。
    cos が負 (ボールが背後) のときは 0 にクランプ。
    `min_distance` 未満では方向が不安定になるので 0 を返す。
    """
    robot = env.scene[robot_cfg.name]
    ball = env.scene[ball_cfg.name]
    offset_w = ball.data.root_pos_w - robot.data.root_pos_w
    offset_b = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), offset_w)
    dist_xy = torch.norm(offset_b[:, :2], dim=1)
    cos_theta = offset_b[:, 0] / (dist_xy + 1e-6)
    reward = torch.clamp(cos_theta, min=0.0, max=1.0)
    near = dist_xy < min_distance
    return torch.where(near, torch.zeros_like(reward), reward)


def robot_behind_ball(
    env: ManagerBasedRLEnv,
    command_name: str = "kick_direction",
    min_distance: float = 0.15,
    engage_distance: float = 1.0,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ロボットが「キック方向から見てボールの後ろ側」かつ「ボールに近い」ほど大きい
    [0, 1] の報酬。

    ロボット→ボール方向の単位ベクトルと ``kick_direction`` (ワールド単位ベクトル) の
    内積を取る。+1 ならロボットはボールの真後ろ (前進すればボールをキック方向へ押せる
    理想配置)、-1 なら逆側 (前進するとボールを目標と反対に蹴ってしまう配置)。

    Why 密な非ポテンシャル形式: 良い配置に早く着くほど報酬を受け取れるステップ数が
    増えるので、累積報酬として「なるべく早く位置合わせする」挙動が自然に誘導される。

    Why 近接ゲート (``engage_distance``): 距離に依存しない素の密報酬だと、ボールから
    遠い後ろ側で「居座る」だけで永久に報酬を稼げてしまい (farmable)、接近してキック
    する危険・労力を避ける局所最適に落ちる。``proximity = clamp(1 - dist/engage)`` を
    掛けて、ボールに近いほど報酬が大きくなるようにすることで「後ろ側 かつ 接近」を
    要求し、回り込んだ後そのまま接近 → 接触 → キックへ繋がるようにする。

    逆側 (内積 < 0) は 0 にクランプして「ゼロ報酬」とする (積極的な罰はしない)。
    ``min_distance`` 未満では方向が不安定になるので 0 を返す。
    """
    robot = env.scene[robot_cfg.name]
    ball = env.scene[ball_cfg.name]
    to_ball = ball.data.root_pos_w[:, :2] - robot.data.root_pos_w[:, :2]
    dist = torch.norm(to_ball, dim=1)
    to_ball_unit = to_ball / (dist.unsqueeze(-1) + 1e-6)
    kick_dir = env.command_manager.get_term(command_name).command  # (N, 2) 単位ベクトル
    align = (to_ball_unit * kick_dir).sum(dim=1)  # [-1, 1]
    # ボールに近いほど 1、engage_distance 以遠で 0 になる近接係数。
    proximity = torch.clamp(1.0 - dist / engage_distance, 0.0, 1.0)
    reward = torch.clamp(align, min=0.0, max=1.0) * proximity
    near = dist < min_distance
    return torch.where(near, torch.zeros_like(reward), reward)


# ボールに触っていると報酬を得る。これを最後までオンにしていると蹴るよりも触ってしまうため、
# カリキュラムで途中で重みを途中で下げる等した方がよさそう。
def touch_ball(env: ManagerBasedRLEnv) -> torch.Tensor:
    contact_threshould = 0.1
    sensor_right = env.scene.sensors["contact_balls_right"]
    sensor_left = env.scene.sensors["contact_balls_left"]
    force_right = torch.norm(sensor_right.data.force_matrix_w[:,0,0],p=2,dim=1)
    force_left = torch.norm(sensor_left.data.force_matrix_w[:,0,0],p=2,dim=1)
    has_contact = torch.where(force_right > contact_threshould,1.0,0.0) + torch.where(force_left > contact_threshould,1.0,0.0)
    return torch.clip(has_contact,min=0.0,max=1.0)

def base_lin_vel_xy_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """ロボットの xy 平面の線速度の L2 二乗和をペナルティとして返す。"""
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_lin_vel_w[:, :2]), dim=1)


def joint_power_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """関節の機械パワー |torque * joint_vel| の総和 [W] をペナルティとして返す。

    トルク単体 (dof_torques_l2) は「支え続けるだけ」の静的な保持トルクも罰してしまうが、
    パワーは実際に仕事をしている動き (高速に振り回す・拮抗して押し合う) だけを罰する。
    絶対値和なので回生 (負のパワー) も等しくコストとして扱う。
    """
    asset = env.scene[asset_cfg.name]
    power = asset.data.applied_torque[:, asset_cfg.joint_ids] * asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(power), dim=1)


def joint_power_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """関節の機械パワー (torque * joint_vel) の二乗和をペナルティとして返す。

    joint_power_l1 と違い、大きなパワーのピークを強く罰する。
    """
    asset = env.scene[asset_cfg.name]
    power = asset.data.applied_torque[:, asset_cfg.joint_ids] * asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(power), dim=1)


def base_ang_vel_z_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """ロボットの z 軸 (yaw) 回転速度の L2 二乗をペナルティとして返す。"""
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_ang_vel_b[:, 2])


def force_touch_ball_downhalf(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    z_upper: float = 0.23,
    z_lower: float = 0.06,
    contact_threshold: float = 0.1,
) -> torch.Tensor:
    """足が望ましい高さ範囲 [z_lower, z_upper] の外でボールに触れたらペナルティ。

    左右それぞれの足について「その足の高さが範囲外」かつ「その足がボールに接触」
    の場合にペナルティを与える。両足同時の場合も最大 1.0 にクリップする。
    """
    robot = env.scene[asset_cfg.name]
    left_foot_idx = robot.find_bodies("left_foot_link")[0][0]
    right_foot_idx = robot.find_bodies("right_foot_link")[0][0]
    left_z = robot.data.body_link_pos_w[:, left_foot_idx, 2]
    right_z = robot.data.body_link_pos_w[:, right_foot_idx, 2]

    out_range_left = (left_z > z_upper) | (left_z < z_lower)
    out_range_right = (right_z > z_upper) | (right_z < z_lower)

    sensor_right = env.scene.sensors["contact_balls_right"]
    sensor_left = env.scene.sensors["contact_balls_left"]
    force_right = torch.norm(sensor_right.data.force_matrix_w[:, 0, 0], p=2, dim=1)
    force_left = torch.norm(sensor_left.data.force_matrix_w[:, 0, 0], p=2, dim=1)
    touch_left = force_left > contact_threshold
    touch_right = force_right > contact_threshold

    penalty_left = (touch_left & out_range_left).float()
    penalty_right = (touch_right & out_range_right).float()
    return torch.clamp(penalty_left + penalty_right, max=1.0)

def feet_landing_impact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """着地時の衝撃力に応じてペナルティを与える報酬関数 (weight < 0 で使う想定)。

    前ステップで airborne (|F| < threshold) だった足が、現ステップで接地状態 (|F| >= threshold)
    になった瞬間を「着地イベント」とみなし、その時の接地力ノルムをそのまま値として返す。
    着地以外 (定常接地中 / 空中) は 0。

    Args:
        env: 学習環境。
        sensor_cfg: 足の Contact sensor (両足の foot body を含める)。
        contact_threshold: 接地判定の力ノルム閾値 [N]。

    Returns:
        環境ごとのペナルティ値 [N], 両足の衝撃力ノルム [N] の合計。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    # net_forces_w_history: [N, history, num_bodies, 3]; index 0 = 最新, 1 = 前ステップ
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    force_mag = forces.norm(dim=-1)  # [N, history, num_bodies]

    current = force_mag[:, 0]
    previous = force_mag[:, 1]

    landing = (current >= contact_threshold) & (previous < contact_threshold)
    impact_force = torch.where(landing, current, torch.zeros_like(current))

    return impact_force.sum(dim=1)


def feet_landing_vel(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot_link"),
    contact_threshold: float = 1.0,
    vertical_only: bool = True,
) -> torch.Tensor:
    """着地瞬間の足の速度に応じてペナルティを与える報酬関数 (weight < 0 で使う想定)。

    `feet_landing_impact` が「着地時の接地力」を罰するのに対し、本関数は「着地時の足の速度」
    を罰する。前ステップで airborne (|F| < threshold) だった足が、現ステップで接地状態
    (|F| >= threshold) になった瞬間を「着地イベント」とみなし、その時の足の速度を値として返す。
    速度が大きいほど地面を強く踏みつけている (=硬い着地) ことを意味するため、これを抑制すると
    柔らかく接地する歩容を促せる。着地以外 (定常接地中 / 空中) は 0。

    Args:
        env: 学習環境。
        sensor_cfg: 足の Contact sensor (両足の foot body を含める)。着地イベント判定に使う。
        asset_cfg: 足の速度を取る Articulation。sensor_cfg と同じ足 body を同じ順序で指す必要がある。
        contact_threshold: 接地判定の力ノルム閾値 [N]。
        vertical_only: True のとき鉛直方向の下向き速度 |v_z| のみを対象にする (踏みつけの直接原因)。
            False のときは足速度の 3D ノルムを使う (水平方向の擦り・滑りも抑制)。

    Returns:
        環境ごとのペナルティ値 [m/s], 着地した足の速度の合計。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]

    # net_forces_w_history: [N, history, num_bodies, 3]; index 0 = 最新, 1 = 前ステップ
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    force_mag = forces.norm(dim=-1)  # [N, history, num_feet]
    current = force_mag[:, 0]
    previous = force_mag[:, 1]
    landing = (current >= contact_threshold) & (previous < contact_threshold)  # [N, num_feet]

    # 足の速度 (world frame)。body_lin_vel_w は現ステップ値のみ取得可能なため着地直前を最新値で近似。
    foot_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :]  # [N, num_feet, 3]
    if vertical_only:
        vel_mag = foot_vel[:, :, 2].abs()  # |v_z|
    else:
        vel_mag = foot_vel.norm(dim=-1)

    impact_vel = torch.where(landing, vel_mag, torch.zeros_like(vel_mag))
    return impact_vel.sum(dim=1)


def feet_heel_strike(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot_link"),
    contact_threshold: float = 1.0,
    target_pitch: float = 0.2,
    std: float = 0.15,
    pitch_sign: float = 1.0,
    command_name: str = "base_velocity",
    cmd_threshold: float = 0.1,
) -> torch.Tensor:
    """着地の瞬間に「かかとから接地する」姿勢 (つま先上げ=背屈) を促す報酬関数 (weight > 0 で使う想定)。

    前ステップで airborne (|F| < threshold) だった足が、現ステップで接地状態 (|F| >= threshold) に
    なった瞬間を「着地イベント」とみなす。その瞬間の足のピッチ角が、かかと側が下がった姿勢
    (``target_pitch``) に近いほど大きい報酬を与える。これにより、足裏ベタ着き/つま先着地ではなく、
    かかとから接地する歩容を促す。着地以外 (定常接地中 / 空中) は 0。

    立ち止まり時 (コマンド速度 < ``cmd_threshold``) は、接地閾値付近のノイズで擬似的な着地イベントが
    頻発し、足を ``target_pitch`` 方向に傾ける勾配が効いてしまう (足の傾き/微振動の原因)。これを防ぐため、
    停止時は報酬を 0 にゲートする (``feet_phase`` と同じ停止判定規約)。

    Note:
        足リンクのローカル座標系の取り方によってピッチの符号は変わりうる。学習しても逆 (つま先着地)
        が促進されてしまう場合は ``pitch_sign`` を ``-1.0`` に反転すること。デバッグ時は
        ``send_data_stream`` で着地時の ``pitch`` 値を確認すると符号を特定しやすい。

    Args:
        env: 学習環境。
        sensor_cfg: 足の Contact sensor (両足の foot body を含める)。着地イベント判定に使う。
        asset_cfg: 足の姿勢を取る Articulation。sensor_cfg と同じ足 body を同じ順序で指すこと。
        contact_threshold: 接地判定の力ノルム閾値 [N]。
        target_pitch: 着地時に狙うかかと下がりピッチ角 [rad] (toe-up / 背屈方向を正とする)。
        std: 報酬カーネル幅。``target_pitch`` からの許容ズレの広さ。小さいほどシビアになる。
        pitch_sign: 計測ピッチの符号補正 (+1.0 / -1.0)。toe-up が正になるよう合わせる。
        command_name: 速度コマンド名。停止判定に使う。
        cmd_threshold: 停止判定の速度ノルム閾値 [m/s]。これ未満は立ち止まりとみなし報酬を 0 にする。

    Returns:
        環境ごとの報酬値 (着地イベント時のみ非0、両足合計)。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]

    # net_forces_w_history: [N, history, num_bodies, 3]; index 0 = 最新, 1 = 前ステップ
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    force_mag = forces.norm(dim=-1)  # [N, history, num_feet]
    current = force_mag[:, 0]
    previous = force_mag[:, 1]
    landing = (current >= contact_threshold) & (previous < contact_threshold)  # [N, num_feet]

    # 足のピッチ角 (world frame)。euler_xyz_from_quat は [*, 4] を想定するため平坦化して処理。
    foot_quat = asset.data.body_quat_w[:, asset_cfg.body_ids, :]  # [N, num_feet, 4]
    num_envs, num_feet = foot_quat.shape[0], foot_quat.shape[1]
    _, pitch, _ = euler_xyz_from_quat(foot_quat.reshape(-1, 4))
    pitch = wrap_to_pi(pitch).reshape(num_envs, num_feet)  # [N, num_feet]
    pitch = pitch_sign * pitch

    # かかと下がり (target_pitch) に近い着地ほど高報酬
    heel_reward = torch.exp(-torch.square(pitch - target_pitch) / (std ** 2))
    heel_reward = torch.where(landing, heel_reward, torch.zeros_like(heel_reward))
    reward = heel_reward.sum(dim=1)  # [N]

    # 立ち止まり時 (cmd 速度 < cmd_threshold) は接地ノイズによる擬似着地で足が傾くのを防ぐため 0 にする
    cmd_speed = torch.norm(env.command_manager.get_command(command_name)[:, :3], dim=1)  # [N]
    is_moving = (cmd_speed >= cmd_threshold).float()
    return reward * is_moving


def _stand_still_boost(
    env: ManagerBasedRLEnv,
    command_name: str,
    cmd_threshold: float,
    lin_vel_threshold: float,
    ang_vel_threshold: float,
    scale: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """立ち止まり「かつ実際に静止している」ときだけ penalty 倍率を ``scale`` にするゲート係数を返す。

    cmd 速度が小さい (停止指令) ことに加えて base の実速度も小さい (= 外乱で動かされていない)
    ことを条件にする。これにより、push を受けて base 速度が跳ねた瞬間は倍率が 1.0 に戻り、
    立ち直り (push recovery) のための素早い動作を過度に罰さない。

    Args:
        env: 学習環境。
        command_name: 速度コマンド名。停止指令の判定に使う。
        cmd_threshold: 停止指令とみなす cmd 速度ノルム閾値 [m/s]。
        lin_vel_threshold: 静止とみなす base xy 線速度ノルム閾値 [m/s]。これを超えたら倍率 1.0。
        ang_vel_threshold: 静止とみなす base yaw 角速度の絶対値閾値 [rad/s]。
        scale: 立ち止まり静止時にかける倍率 (例: 2.0)。
        asset_cfg: base 速度を取る Articulation。

    Returns:
        各環境の倍率 [N], 立ち止まり静止時は ``scale``、それ以外は 1.0。
    """
    cmd_speed = torch.norm(env.command_manager.get_command(command_name)[:, :3], dim=1)
    is_stopped = cmd_speed < cmd_threshold

    asset = env.scene[asset_cfg.name]
    lin_speed = torch.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    ang_speed = asset.data.root_ang_vel_b[:, 2].abs()
    is_still = (lin_speed < lin_vel_threshold) & (ang_speed < ang_vel_threshold)

    boost = is_stopped & is_still
    return torch.where(boost, torch.full_like(cmd_speed, scale), torch.ones_like(cmd_speed))


def action_smoothness_l2(
    env,
    command_name: str = "base_velocity",
    cmd_threshold: float = 0.05,
    stand_still_scale: float = 1.0,
    lin_vel_threshold: float = 0.2,
    ang_vel_threshold: float = 0.2,
):
    # これはcassieのcausal transformer論文から取ってきた
    a = env.action_manager.action
    a_prev = env.action_manager.prev_action
    if not hasattr(env, "_prev_prev_action"):
        env._prev_prev_action = torch.zeros_like(a)
    diff1 = torch.square(a - a_prev)
    diff2 = torch.square(a - 2.0 * a_prev + env._prev_prev_action)
    env._prev_prev_action = a_prev.clone()
    penalty = torch.sum((diff1 + diff2), dim=1)
    # 立ち止まり静止時のみ倍率を上げて、recurrent ポリシー特有の振動を抑える。
    if stand_still_scale != 1.0:
        penalty = penalty * _stand_still_boost(
            env, command_name, cmd_threshold, lin_vel_threshold, ang_vel_threshold, stand_still_scale
        )
    return penalty


def action_rate_l2(
    env,
    command_name: str = "base_velocity",
    cmd_threshold: float = 0.05,
    stand_still_scale: float = 1.0,
    lin_vel_threshold: float = 0.2,
    ang_vel_threshold: float = 0.2,
):
    """標準 action_rate_l2 (``||a_t - a_{t-1}||²``) に立ち止まり静止時の倍率ゲートを加えたもの。

    停止指令かつ base が実際に静止しているときだけ penalty を ``stand_still_scale`` 倍する。
    ゲートの詳細は :func:`_stand_still_boost` 参照。
    """
    a = env.action_manager.action
    a_prev = env.action_manager.prev_action
    penalty = torch.sum(torch.square(a - a_prev), dim=1)
    if stand_still_scale != 1.0:
        penalty = penalty * _stand_still_boost(
            env, command_name, cmd_threshold, lin_vel_threshold, ang_vel_threshold, stand_still_scale
        )
    return penalty


def high_action_smoothness_l2(env):
    """上位ポリシーの高レベル action (歩行コマンド 3D) の平滑性ペナルティ。

    既存の :func:`action_smoothness_l2` と同じ式
    ``||a - a_prev||² + ||a - 2*a_prev + a_prev_prev||²`` を上位 action に対して計算する。
    対象は ``env.action_manager.action`` (= frozen の 22D 関節指令) ではなく、
    ``HierarchicalVecEnvWrapper`` が毎ステップ ``env._prev_high_action`` (clipped 3D) に
    書き込む値。

    リセット直後はペナルティを 0 にする (``episode_length_buf < 2``)。
    """
    a = getattr(env, "_prev_high_action", None)
    if a is None:
        return torch.zeros(env.num_envs, device=env.device)
    # 履歴バッファ。初回呼び出し or 形状不整合なら 0 で再初期化。
    if (not hasattr(env, "_high_action_prev")) or env._high_action_prev.shape != a.shape:
        env._high_action_prev = torch.zeros_like(a)
        env._high_action_prev_prev = torch.zeros_like(a)
    a_prev = env._high_action_prev
    a_prev_prev = env._high_action_prev_prev
    diff1 = torch.square(a - a_prev)
    diff2 = torch.square(a - 2.0 * a_prev + a_prev_prev)
    penalty = torch.sum(diff1 + diff2, dim=1)
    # 履歴更新 (次ステップで使う)
    env._high_action_prev_prev = a_prev.clone()
    env._high_action_prev = a.clone()
    # リセット直後は履歴が前エピソードのものなのでペナルティを無効化
    fresh = env.episode_length_buf < 2
    return torch.where(fresh, torch.zeros_like(penalty), penalty)


def high_action_rate_l2(env):
    """上位ポリシーの高レベル action (歩行コマンド 3D) の action rate ペナルティ。

    1 ステップ差分の L2 二乗: ``||a_t - a_{t-1}||²``。
    対象は ``env.action_manager.action`` (= frozen の 22D 関節指令) ではなく、
    ``HierarchicalVecEnvWrapper`` が ``env._prev_high_action`` に書き込む 3D 歩行コマンド。

    バッファは ``high_action_smoothness_l2`` とは独立 (``_high_action_prev_for_rate``)。
    呼び出し順序に依存しないようにするための分離。
    リセット直後 (``episode_length_buf < 2``) は 0 を返す。
    """
    a = getattr(env, "_prev_high_action", None)
    if a is None:
        return torch.zeros(env.num_envs, device=env.device)
    if (not hasattr(env, "_high_action_prev_for_rate")) or env._high_action_prev_for_rate.shape != a.shape:
        env._high_action_prev_for_rate = torch.zeros_like(a)
    a_prev = env._high_action_prev_for_rate
    penalty = torch.sum(torch.square(a - a_prev), dim=1)
    env._high_action_prev_for_rate = a.clone()
    fresh = env.episode_length_buf < 2
    return torch.where(fresh, torch.zeros_like(penalty), penalty)


def high_action_xy_coactivation(env):
    """上位 action の並進成分 vx と vy が同時に大きいほど大きいペナルティ。

    値は ``|vx| * |vy|``。片軸のみ (x+theta / y+theta) なら 0、小さい混合は
    積なので二次的に小さく実質ノーペナルティ。vx・vy が両方大きい「全部盛り」
    だけを狙い撃ちで抑えることで、x+theta か y+theta のどちらかのモードに寄せる。
    theta(vyaw) は対象外で常に自由。

    対象は ``HierarchicalVecEnvWrapper`` が ``env._prev_high_action`` に書き込む
    clipped な 3D 歩行コマンド (vx, vy, vyaw)。
    """
    a = getattr(env, "_prev_high_action", None)
    if a is None:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.abs(a[:, 0]) * torch.abs(a[:, 1])


def fix_stance_foot_pos(env: ManagerBasedRLEnv,asset_cfg: SceneEntityCfg ) -> torch.tensor:
    robot = env.scene[asset_cfg.name]
    stance_foot_vel = robot.data.body_com_vel_w[:,asset_cfg.body_ids,:2].squeeze(1) # x,y
    stance_foot_vel_sum = torch.linalg.norm(stance_foot_vel,dim=1)
    return stance_foot_vel_sum.squeeze()


def com_jerk_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """全身重心 (CoM) 位置の jerk の二乗ノルムを罰する報酬関数 (weight < 0 で使う想定)。

    jerk (躍度) は加速度の時間微分。CoM 速度 v の二階差分で近似する::

        jerk_t ≈ (v_t - 2 v_{t-1} + v_{t-2}) / dt²        [m/s³]

    重心の動きの急変 (カクつき) を罰することで、滑らかな体重移動を促す。
    全身 CoM 速度は各 body の CoM 速度を質量で加重平均して求める::

        v_com = Σ_i m_i v_i / Σ_i m_i        (world frame)

    履歴 (v_{t-1}, v_{t-2}) は env 上のバッファに保持する。リセット直後は前エピソードの
    履歴が混ざるため、エピソード開始 2 ステップ (``episode_length_buf < 2``) は 0 を返す
    (``action_smoothness_l2`` / ``high_action_smoothness_l2`` と同じ規約)。

    Args:
        env: 学習環境。
        asset_cfg: CoM を計算する Articulation。全身を対象にするため body は絞らない。

    Returns:
        環境ごとのペナルティ値 [(m/s³)²], shape (N,)。
    """
    asset = env.scene[asset_cfg.name]

    # 全身 CoM 速度 (world frame) = Σ m_i v_i / Σ m_i
    masses = asset.data.default_mass.to(env.device)  # [N, num_bodies]
    body_com_vel = asset.data.body_com_vel_w[:, :, :3]  # [N, num_bodies, 3]
    total_mass = masses.sum(dim=1, keepdim=True).clamp(min=1e-6)  # [N, 1]
    com_vel = (masses.unsqueeze(-1) * body_com_vel).sum(dim=1) / total_mass  # [N, 3]

    # 履歴バッファ (初回 or 形状不整合なら現在値で初期化)
    if (not hasattr(env, "_com_vel_prev")) or env._com_vel_prev.shape != com_vel.shape:
        env._com_vel_prev = com_vel.clone()
        env._com_vel_prev_prev = com_vel.clone()

    dt = env.step_dt
    jerk = (com_vel - 2.0 * env._com_vel_prev + env._com_vel_prev_prev) / (dt ** 2)  # [N, 3]
    penalty = torch.sum(torch.square(jerk), dim=1)  # [N]

    # 履歴更新 (次ステップで使う)
    env._com_vel_prev_prev = env._com_vel_prev.clone()
    env._com_vel_prev = com_vel.clone()

    # リセット直後は前エピソードの速度が二階差分に混ざるのでペナルティを無効化
    fresh = env.episode_length_buf < 2
    return torch.where(fresh, torch.zeros_like(penalty), penalty)


# 蹴り足の z 高さが threshold を超えた量の合計を返す (penalty 用 / weight を負にする)。
# Why threshold: キック動作中の一時的な持ち上げは許容したいので、地面付近はペナルティ 0 にする。
# 蹴った後に足を地面まで戻させるための報酬。
def foot_height_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    threshold: float = 0.08,
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    foot_z = robot.data.body_pos_w[:, asset_cfg.body_ids, 2]
    excess = (foot_z - threshold).clamp(min=0.0)
    return excess.sum(dim=1)


def compute_zmp_xy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """力学ベース ZMP の XY を world frame で返す (E, 2)。"""
    robot = env.scene[asset_cfg.name]
    g = 9.81
    m  = robot.data.default_mass.to(env.device)      # (E, B)
    pc = robot.data.body_com_pos_w                   # (E, B, 3)  無ければ body_pos_w
    ac = robot.data.body_lin_acc_w                   # (E, B, 3)  無ければ body_acc_w の線形成分

    z0 = pc[..., 2].min(dim=1, keepdim=True).values  # 接地高さ近似(最下リンク)
    wz    = m * (ac[..., 2] + g)                     # (E, B)
    denom = wz.sum(1).clamp(min=1e-6)                # (E,)
    px = (wz * pc[..., 0] - m * ac[..., 0] * (pc[..., 2] - z0)).sum(1) / denom
    py = (wz * pc[..., 1] - m * ac[..., 1] * (pc[..., 2] - z0)).sum(1) / denom
    return torch.stack([px, py], dim=-1)             # (E, 2)


def zmp_support_center(
    env: ManagerBasedRLEnv,
    sigma: float = 0.08,            # [m] 距離スケール。足裏半長より少し小さめが目安
    force_threshold: float = 20.0, # [N] 接地判定の Fz しきい値
    ema_alpha: float = 0.2,        # ZMP の平滑化係数。1.0 で無効
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # ZMP 力学は全身質量で計算するため全リンク
    foot_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot_link"),  # 支持基準点用の足リンク
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot_link"),
) -> torch.Tensor:
    """ZMP と支持基準点(片脚=立脚足中心 / 両足=両足中点)の距離を exp カーネルで報酬化。"""
    robot   = env.scene[asset_cfg.name]
    contact = env.scene.sensors[sensor_cfg.name]

    # foot_asset_cfg は足リンクのみ、sensor_cfg と本数が一致している必要がある。
    # asset_cfg(全身)を foot_ids に使うと body 数が contact sensor とずれてブロードキャストに失敗する。
    foot_ids = foot_asset_cfg.body_ids                              # 足リンクの body id
    foot_xy  = robot.data.body_pos_w[:, foot_ids, :2]               # (E, F, 2)
    fz       = contact.data.net_forces_w[:, sensor_cfg.body_ids, 2].clamp(min=0.0)  # (E, F)

    # --- 支持基準点:接地している足の XY 平均 ---
    in_contact = fz > force_threshold                               # (E, F) bool
    w     = in_contact.float()                                      # (E, F)
    denom = w.sum(1, keepdim=True).clamp(min=1.0)                   # (E, 1)
    ref_xy = (foot_xy * w.unsqueeze(-1)).sum(1) / denom            # (E, 2)

    # --- ZMP(EMA で平滑化)---
    zmp_xy = compute_zmp_xy(env, asset_cfg)                         # (E, 2)
    if ema_alpha < 1.0:
        prev = getattr(env, "_zmp_ema", None)
        if prev is None or prev.shape[0] != zmp_xy.shape[0]:
            prev = zmp_xy.detach()
        zmp_xy = ema_alpha * zmp_xy + (1.0 - ema_alpha) * prev
        env._zmp_ema = zmp_xy.detach()

    # --- exp カーネル ---
    d = torch.norm(zmp_xy - ref_xy, dim=-1)                         # (E,)
    reward = torch.exp(-(d ** 2) / (sigma ** 2))

    # 遊脚相(無接地)は基準点が定義できないので 0 にゲート
    any_contact = in_contact.any(1)
    return torch.where(any_contact, reward, torch.zeros_like(reward))

# ---------------------------------------------------------------------------
# その場高速回転タスク (K1FlatTurnCfg) 用の報酬
# ---------------------------------------------------------------------------
# NOTE (実行順序の罠): ``ManagerBasedRLEnv.step`` は
#   reward → reset → command_manager.compute → obs
# の順に走る。したがって報酬計算の時点で
# ``env.command_manager.get_command("base_velocity")`` は **1 ステップ古い**。
# 以下の報酬はコマンド項の ``heading_error`` プロパティ (毎回 robot.data.heading_w を
# live 参照して wrap(ψ_target - ψ_current) を計算し直す) から読むことで常に最新値を使う。


def _heading_error(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """``TargetHeadingCommand`` から最新の残り角 Δψ [rad] を取り出す。"""
    return env.command_manager.get_term(command_name).heading_error


def track_heading_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """目標ヘディングへの追従報酬 ``exp(-Δψ² / std²)``。

    毎ステップ積算されるので「早く着くほどエピソード総報酬が大きい」という形で
    「なるべく早く」が自動的に符号化される。別途の時間ペナルティは不要。

    速度追従と同じく std の広い「粗い」項と狭い「鋭い」項を重ねて使う想定
    (flat_env_cfg.py の track_lin_vel_xy_coarse のコメント参照):
    粗い項が遠方で勾配を供給し、鋭い項が最終的な停止精度を出す。
    """
    err = _heading_error(env, command_name)
    return torch.exp(-torch.square(err) / (std**2))


def heading_progress(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    max_rate: float = 3.0,
) -> torch.Tensor:
    """残り角を「詰めた速さ」を [-1, 1] で返す shaping 項。

    ``(|Δψ_{t-1}| - |Δψ_t|) / (max_rate * dt)`` を [-1, 1] に clamp したもの。
    スクラッチ学習の初期では exp カーネルの勾配だけでは「とにかく回る」動機が
    弱いので、角度を詰める行為そのものを直接報酬する。``max_rate`` [rad/s] は
    正規化の基準となる想定最大 yaw レートで、これを超えて詰めても +1 で頭打ちになる。

    コマンド再サンプリング直後は Δψ が不連続に飛ぶため、その 1 ステップは 0 にする。
    """
    err_abs = _heading_error(env, command_name).abs()

    prev = getattr(env, "_heading_progress_prev", None)
    if prev is None or prev.shape != err_abs.shape:
        prev = err_abs.clone()
        env._heading_progress_prev = prev

    delta = prev - err_abs
    env._heading_progress_prev = err_abs.clone()

    scale = max(float(max_rate) * env.step_dt, 1e-6)
    reward = torch.clamp(delta / scale, min=-1.0, max=1.0)

    # 再サンプリング/リセット直後の飛びを除外する。
    # - |delta| が 1 ステップで到達不能なほど大きい: コマンド再サンプリング
    # - episode_length_buf <= 1: エピソード開始直後 (報酬計算は reset より前に走るので、
    #   リセット後の最初の報酬計算では buf == 1 になる)
    jumped = delta.abs() > (scale * 4.0)
    invalid = jumped | (env.episode_length_buf <= 1)
    return torch.where(invalid, torch.zeros_like(reward), reward)


def settle_ang_stillness(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    std: float = 0.15,
    error_threshold: float = 0.087,
    axis_ids: Sequence[int] = (2,),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """目標角に到達している間だけ、上体の角速度が小さいほど高い報酬。

    実機 (MuJoCo) 検証で「その場回転して停止した後、上体を揺らしながら待機する」挙動が
    観測された。**揺れは yaw 方向の振動** (目標角のまわりで首を振る) で、自己位置推定・
    認識に悪影響があるため必ず消す必要がある (ユーザー要件)。

    既定の ``axis_ids=(2,)`` は yaw のみを見る。``track_heading_exp`` が「位置」
    (残り角) を、本項が「速度」(yaw レート) を抑えるので、両者は微分項の関係にあり
    リミットサイクル的な振動を止めるのに効く。

    既存の抑制項では止まらない:
      ``ang_vel_xy_l2`` は **roll/pitch しか見ておらず yaw は対象外**。加えて二乗
      ペナルティなので低振幅域で勾配が消える (±5° @1Hz で総報酬の 0.7% 相当)。
    そこで到達中のみゲートした exp カーネルで低振幅域に強い勾配を与える
    (:func:`settle_stillness` の角速度版)。

    Args:
        axis_ids: ``root_ang_vel_b`` のどの軸を見るか。既定は yaw のみ ``(2,)``。
            roll/pitch も含めたい場合は ``(0, 1, 2)``。

    NOTE: 揺れが「足裏を接地したまま微小回転して最後の数度を詰める」機構になっている
          可能性がある。抑えると最終到達精度が落ちるおそれがあるので、導入後は
          eval_turn_accuracy.py で誤差分布を必ず再測定すること。
    """
    err = _heading_error(env, command_name).abs()
    asset = env.scene[asset_cfg.name]
    ids = list(axis_ids)
    ang_sq = torch.sum(torch.square(asset.data.root_ang_vel_b[:, ids]), dim=1)
    reward = torch.exp(-ang_sq / (std**2))
    return reward * (err < float(error_threshold))


def settle_ang_vel_l1(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    error_threshold: float = 0.087,
    deadband: float = 0.0,
    axis_ids: Sequence[int] = (2,),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """到達中の上体角速度 (既定 yaw) の L1 ペナルティ (揺れの上限なし抑制)。

    :func:`settle_ang_stillness` (exp 報酬) とペアで使う:

      * exp 報酬はゼロ近傍に強い勾配を持つが **上限が weight で頭打ち**になるため、
        揺れることで他の項 (track_heading_sharp 最大 +5.0 など) の利得が上回ると
        競り負けうる。
      * 本項は振幅に比例して際限なく増えるので、大きな揺れは必ず純損になる。

    自己位置推定・認識の都合で上体の揺れは**必ず消す必要がある** (ユーザー要件) ため、
    「勾配を作る exp」と「上限を作らない L1」の二段構えにしている。

    L1 (絶対値) を使うのは、二乗だと低振幅域で勾配が消えるため
    (既存の ang_vel_xy_l2 は **roll/pitch しか見ていない** うえ二乗なので、
     ±5° のスウェイに対し総報酬の 0.7% しか圧を持てなかった)。

    Args:
        axis_ids: ``root_ang_vel_b`` のどの軸を見るか。既定は yaw のみ ``(2,)``。
    """
    err = _heading_error(env, command_name).abs()
    asset = env.scene[asset_cfg.name]
    ids = list(axis_ids)
    ang = asset.data.root_ang_vel_b[:, ids].abs().sum(dim=1)
    if deadband > 0.0:
        ang = (ang - float(deadband)).clamp(min=0.0)
    return ang * (err < float(error_threshold))


def foot_spin_in_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_threshold: float = 1.0,
    deadband: float = 0.0,
) -> torch.Tensor:
    """接地中の足の鉛直軸まわり角速度 (スピン) を罰する。

    **これはシミュレータのモデル補正であり、有効な戦略への罰ではない。**

    実機・MuJoCo では足裏が地面をスピンする際にトーショナル摩擦が抵抗トルクを生むが、
    IsaacLab ではこれを K1 に適用できない:

      * 摩擦係数 (``RigidBodyMaterialCfg``) は並進の滑りにしか効かない
      * スピン抵抗を決める ``CollisionPropertiesCfg.torsional_patch_radius`` は、
        URDF→USD 変換が collision prim をインスタンス化するため適用できない
        (URDF 変換器は ``make_instanceable`` を参照せず instanceable 固定)

    結果として Isaac 内では足裏が実質無抵抗でスピンでき、方策は「接地したまま捻る」
    戦略に居座った。摩擦 DR を平均 0.82→1.65 に上げても、踏み替え報酬を 5 倍にしても
    片足支持時間は 0.0040→0.0037 と不変だった (捻りのコストが 0 なので当然)。

    その帰結が sim2sim ギャップで、Isaac では 130-180° の成功率 97.7% なのに MuJoCo
    ではほとんど失敗する。破綻率は必要スピン量に比例して増えていた
    (0-50°: 0.3% / 50-90°: 0.4% / 90-130°: 0.9% / 130-180°: 2.0%)。

    本項はその欠落コストを報酬側で代行する。Coulomb 摩擦の散逸は |ω| に比例するので
    **L1 (絶対値)** を使う。二乗だと低速域で勾配が消え、狙った「スピンを避ける」圧が
    かからない (settle_stillness で同じ罠を踏んだ)。

    Args:
        sensor_cfg: 足の接触センサ (``.*_foot_link``)。
        asset_cfg: 足の body (``.*_foot_link``)。
        contact_threshold: 接地とみなす接触力 [N]。
        deadband: この角速度 [rad/s] までは無罰。着地時の微小な回転を許す場合に使う。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = (
        contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
        > contact_threshold
    )
    asset = env.scene[asset_cfg.name]
    spin = asset.data.body_ang_vel_w[:, asset_cfg.body_ids, 2].abs()
    if deadband > 0.0:
        spin = (spin - float(deadband)).clamp(min=0.0)
    return torch.sum(spin * contacts, dim=1)


def settle_stillness(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    std: float = 0.12,
    error_threshold: float = 0.087,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """目標角に到達している間だけ、機体が静止しているほど高い報酬 ``exp(-‖v_xy‖²/std²)``。

    実測 (2026-09-13, warm-start run) で ``settled_speed`` が 0.17-0.22 m/s から
    570 iter にわたって下がらず停滞した。原因は到達中の報酬収支:

      track_heading_sharp  +5.0 × ~1.0 = +5.0
      track_heading_coarse             = +3.0
      base_lin_vel_xy (v=0.20)  -1.0 × 0.04   = -0.04
      base_lin_vel_xy (v=0.05)  -1.0 × 0.0025 = -0.0025

    静止圧が合計の 0.5% しかなく、さらに **二乗ペナルティは低速域で勾配が消える**ため
    0.2 → 0.05 m/s に下げる動機がほとんど無かった。``_stand_still_boost`` による
    ×3 倍率は action の平滑性にしか効かず、機体の並進速度は見ていない。

    そこで低速域で強い勾配を持つ exp カーネルを、到達中のみゲートして加える。
    std=0.12 のとき v=0.05 → 0.84、v=0.20 → 0.06 と、狙った帯域で差が大きい。

    NOTE: 角速度は含めない。目標角からのずれは ``track_heading_exp`` (sharp は
    std=0.15 rad) が既に強く罰しており、二重掛けになるため。
    """
    err = _heading_error(env, command_name).abs()
    asset = env.scene[asset_cfg.name]
    speed_sq = torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1)
    reward = torch.exp(-speed_sq / (std**2))
    return reward * (err < float(error_threshold))


def feet_air_time_heading(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
    command_name: str = "base_velocity",
    error_threshold: float = 0.087,
) -> torch.Tensor:
    """``feet_air_time_positive_biped`` の速度ゲートを「残り角ゲート」に置換したもの。

    本家 (isaaclab_tasks ... velocity/mdp/rewards.py:49) は最後に
    ``reward *= ||cmd[:, :2]|| > 0.1`` を掛けるが、その場回転タスクでは
    ``cmd[:, :2]`` が恒等的に 0 なので**報酬が常に 0 になってしまう**。
    そこで「まだ目標に着いていない (``|Δψ| > error_threshold``) ときだけ
    片足支持の継続時間を報酬する」形に置き換える。

    これにより、回転中は足を持ち上げた歩容 (すり足でなく) が促され、
    目標に着いたら足踏みが報酬されなくなって静止に落ち着く。
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # 目標に十分近い (= 止まるべき) ときは足踏みを報酬しない
    reward = reward * (_heading_error(env, command_name).abs() > float(error_threshold))
    return reward


def base_xy_drift_l2(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """コマンド発行時の xy 位置からの変位² をペナルティとして返す (「その場」の担保)。

    基準位置は ``TargetHeadingCommand.origin_pos_w`` (再サンプリングのたびに取り直す)。
    速度そのものを罰する :func:`base_lin_vel_xy_l2` と違い、ゆっくりした一方向の
    ドリフトが積み上がるのを直接罰せる。
    """
    asset = env.scene[asset_cfg.name]
    origin = env.command_manager.get_term(command_name).origin_pos_w
    return torch.sum(torch.square(asset.data.root_pos_w[:, :2] - origin), dim=1)



##
# 歩行 ⇄ 回転の遷移学習用: モードゲート
##


class mode_gated(ManagerTermBase):
    """内側の報酬項を `TransitionCommand` のモードでゲートする (逆モード中は 0)。

    歩行専用の報酬 (速度追従・位相・Hip_Yaw 偏差など) と回転専用の報酬 (ヘディング追従・
    その場保持など) は、逆のモードでは「誤った目標」を追うことになる。両方を 1 つの
    RewardsCfg に並べるために、各項をこのクラスで包んでモード一致時のみ値を通す。

    使い方 (cfg 側)::

        RewTerm(func=mode_gated, weight=w, params={
            "mode": MODE_WALK,             # この報酬が有効なモード
            "func": mdp.track_lin_vel_xy_yaw_frame_exp,   # 内側の報酬 (関数 or ManagerTermBase 派生クラス)
            "params": {"command_name": "base_velocity", "std": 0.5},   # 内側の params
        })

    内側の ``params`` に含まれる ``SceneEntityCfg`` は RewardManager が解決しない
    (トップレベルの params しか見ない) ので、ここで ``resolve`` する。内側がクラス項
    (状態を持つ報酬) の場合はここで生成し、``reset`` も委譲する。
    """

    def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        inner = cfg.params["func"]
        inner_params = dict(cfg.params.get("params") or {})
        for value in inner_params.values():
            if isinstance(value, SceneEntityCfg):
                value.resolve(env.scene)
        if inspect.isclass(inner):
            if not issubclass(inner, ManagerTermBase):
                raise TypeError(f"mode_gated: 内側のクラス項は ManagerTermBase 派生であること (received {inner}).")
            inner_cfg = copy.copy(cfg)
            inner_cfg.func = inner
            inner_cfg.params = inner_params
            self._inner = inner(cfg=inner_cfg, env=env)
            self._inner_params: dict = {}
        else:
            self._inner = inner
            self._inner_params = inner_params
        self._mode = int(cfg.params["mode"])
        self._command_name = str(cfg.params.get("command_name", "base_velocity"))

    def reset(self, env_ids: Sequence[int] | None = None):
        if isinstance(self._inner, ManagerTermBase):
            self._inner.reset(env_ids=env_ids)

    def __call__(
        self,
        env: "ManagerBasedRLEnv",
        mode: int,
        func,
        params: dict | None = None,
        command_name: str = "base_velocity",
    ) -> torch.Tensor:
        value = self._inner(env, **self._inner_params)
        active = env.command_manager.get_term(self._command_name).mode == self._mode
        return value * active.to(value.dtype)


__all__ = [
    "mode_gated",
    "minimum_height",
    "track_heading_exp",
    "heading_progress",
    "feet_air_time_heading",
    "settle_stillness",
    "settle_ang_stillness",
    "settle_ang_vel_l1",
    "foot_spin_in_contact",
    "base_xy_drift_l2",
    "base_lin_vel_xy_l2",
    "feet_slide_deadband",
    "track_lin_vel_xy_discrete_exp",
    "track_ang_vel_z_discrete_exp",
    "feet_distance",
    "feet_phase",
    "feet_close_penalty",
    "joint_mirror_symmetry",
    "feet_parallel_to_ground",
    "both_feet_not_in_contact",
    "foot_clearance_ji",
    "feet_height_bezier",
    "feet_stride_length",
    "feet_landing_impact",
    "feet_landing_vel",
    "compute_zmp_xy",
    "zmp_support_center",
]

# ---------------------------------------------------------------------------
# ドリブル (Isaac-Velocity-Flat-K1-Dribble-Target-v0) 用の報酬
# ---------------------------------------------------------------------------
# 目標点は dribble_target コマンドの pos_command_w (= 現在のウェイポイント、ワールド xy)。


def _dribble_target_w(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return env.command_manager.get_term(command_name).pos_command_w[:, :2]


def _potential_progress(
    env: ManagerBasedRLEnv, key: str, dist: torch.Tensor, max_progress_per_step: float | None
) -> torch.Tensor:
    """距離のポテンシャル差 ``dist_{t-1} - dist_t`` を返す (近づくと正)。

    エピソード総和は ``dist_0 - dist_final`` に telescope するので、往復や居座りでは稼げない。
    リセット直後 (episode_length_buf < 2) は距離が不連続に飛ぶので 0。目標の再サンプリングや
    ウェイポイント切替でも距離が飛ぶので、|progress| を ``max_progress_per_step`` でクランプする。
    """
    prev = env.__dict__.get(key)
    if prev is None or prev.shape != dist.shape:
        env.__dict__[key] = dist.clone()
        return torch.zeros_like(dist)
    progress = prev - dist
    env.__dict__[key] = dist.clone()
    if max_progress_per_step is not None:
        progress = torch.clamp(progress, -max_progress_per_step, max_progress_per_step)
    fresh = env.episode_length_buf < 2
    # 2026-12-06: 前のステップの最後に経路を作り直した env (WaypointPose2dCommand.replanned) は、経路が変わって
    # 距離が飛ぶので 0 にする (ポテンシャルを新しい経路で取り直す)。
    replanned = env.__dict__.get("_dribble_replanned")
    if replanned is not None and replanned.shape == fresh.shape:
        fresh = fresh | replanned
    return torch.where(fresh, torch.zeros_like(progress), progress)


def ball_progress_to_target(
    env: ManagerBasedRLEnv,
    command_name: str = "dribble_target",
    max_progress_per_step: float | None = 0.05,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ボール→目標点の距離の 1 ステップ減少量 [m] (ポテンシャル形式、±0.05m/step でクランプ)。

    2026-09-23 に「瞬間速度をそのまま報酬にする」旧実装を、approach_ball_progress と同じ
    ポテンシャル形式に書き換えた (強く蹴って即転倒する reward hacking 対策)。
    """
    ball = env.scene[ball_cfg.name]
    dist = torch.norm(_dribble_target_w(env, command_name) - ball.data.root_pos_w[:, :2], dim=1)
    return _potential_progress(env, "_dribble_prev_ball_target_dist", dist, max_progress_per_step)


def robot_progress_to_target(
    env: ManagerBasedRLEnv,
    command_name: str = "dribble_target",
    max_progress_per_step: float | None = 0.05,
    behind_offset: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ロボット→目標点の距離の 1 ステップ減少量 [m] (ball_progress_to_target と同じポテンシャル形式)。

    2026-10-12: 「その場足踏み」局所解対策。ロボット自身の並進を直接評価する報酬が無かった。

    2026-10-30: ``behind_offset`` > 0 のとき、距離を「ロボット → ボールの裏 → 目標」の道のり
    ``|r - s| + |s - g|`` にする (``s = b - u * behind_offset``、``u`` はボール→目標の単位ベクトル)。
    ロボットがボールの後ろにいる普段のドリブルでは ``|r - g|`` とほぼ同じ値。ボールが目標を越えて
    ロボットがボールと目標の間に挟まったとき (time_out の全件がこの形で、ボールの手前 1.0 m で
    止まっていた) だけ、ボールの裏へ回り込むことが得になる。状態だけで決まる量の差分なので、
    往復で稼ぐことはできない。
    """
    robot = env.scene[asset_cfg.name]
    target = _dribble_target_w(env, command_name)
    robot_xy = robot.data.root_pos_w[:, :2]
    if behind_offset == 0.0:
        dist = torch.norm(target - robot_xy, dim=1)
    else:
        ball_xy = env.scene[ball_cfg.name].data.root_pos_w[:, :2]
        to_target = target - ball_xy
        ball_target = torch.norm(to_target, dim=1)
        u = to_target / ball_target.clamp(min=1e-6).unsqueeze(1)
        u = torch.where((ball_target > 1e-3).unsqueeze(1), u, torch.zeros_like(u))
        staging = ball_xy - u * behind_offset
        dist = torch.norm(staging - robot_xy, dim=1) + torch.norm(target - staging, dim=1)
    return _potential_progress(env, "_dribble_prev_robot_target_dist", dist, max_progress_per_step)


def robot_speed_over_limit(
    env: ManagerBasedRLEnv,
    limit: float = 1.0,
    tau: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """ならした水平速度が ``limit`` [m/s] を超えた分の 2 乗 (weight を負にしてペナルティにする)。

    2026-10-28: 速さの上限。progress 報酬のクランプ (±0.02 m/step) では平均は下がったがピークが残り、
    MuJoCo では転倒 1.0〜0.5 秒前の速さが 1.28〜1.34 m/s に集中していた。歩行の 1 歩ごとの揺れで
    罰しないよう、水平速度ベクトルを時定数 ``tau`` [s] の指数移動平均でならしてから大きさを見る
    (評価の「0.5 秒平均の速さ」に近い量)。エピソードの最初のステップは今の速度で初期化する。
    """
    robot = env.scene[asset_cfg.name]
    v = robot.data.root_lin_vel_w[:, :2]
    ema = env.__dict__.get("_dribble_speed_ema")
    if ema is None or ema.shape != v.shape:
        ema = v.clone()
    alpha = min(1.0, env.step_dt / tau)
    fresh = (env.episode_length_buf < 2).unsqueeze(1)
    ema = torch.where(fresh, v, ema + alpha * (v - ema))
    env.__dict__["_dribble_speed_ema"] = ema
    return torch.clamp(torch.norm(ema, dim=1) - limit, min=0.0) ** 2


def ball_control_radius_penalty(
    env: ManagerBasedRLEnv,
    safe_radius: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ロボット-ボール間距離が ``safe_radius`` を超えた分 [m] (超えるまでは 0)。weight は負で使う。"""
    robot = env.scene[asset_cfg.name]
    ball = env.scene[ball_cfg.name]
    dist = torch.norm(ball.data.root_pos_w[:, :2] - robot.data.root_pos_w[:, :2], dim=1)
    return torch.clamp(dist - safe_radius, min=0.0)


def _ball_contact_forces(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """左右の足がボールから受ける接触力 (N, 3) を返す (左, 右)。"""
    left = env.scene.sensors["contact_balls_left"].data.force_matrix_w[:, 0, 0]
    right = env.scene.sensors["contact_balls_right"].data.force_matrix_w[:, 0, 0]
    return left, right


def push_ball_toward_target(
    env: ManagerBasedRLEnv,
    command_name: str = "dribble_target",
    max_reward: float = 1.0,
    contact_threshold: float = 0.1,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """足がボールに触れた瞬間、ボールに加わる力が「目標方向」を向いているほど大きい報酬 [0, max_reward]。

    速度ではなく接触力の向き (cos) を見るので、強く蹴るほど得にはならない。
    ボールに加わる力は「足がボールから受ける力」の反作用 (符号反転)。
    """
    ball = env.scene[ball_cfg.name]
    to_target = _dribble_target_w(env, command_name) - ball.data.root_pos_w[:, :2]
    to_target = to_target / (torch.norm(to_target, dim=1, keepdim=True) + 1e-6)
    reward = torch.zeros(env.num_envs, device=env.device)
    for force_on_foot in _ball_contact_forces(env):
        force_on_ball = -force_on_foot[:, :2]
        mag = torch.norm(force_on_ball, dim=1)
        cos = (force_on_ball * to_target).sum(dim=1) / (mag + 1e-6)
        reward = reward + torch.where(mag > contact_threshold, cos.clamp(min=0.0), torch.zeros_like(cos))
    return torch.clamp(reward, 0.0, max_reward)


def ball_proximity_to_target(
    env: ManagerBasedRLEnv,
    command_name: str = "dribble_target",
    max_reward: float = 1.0,
    distance_scale: float = 2.0,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ボールが目標に近いほど大きい密な報酬 ``exp(-d / distance_scale)`` ([0, max_reward] にクランプ)。

    NOTE: 2026-09-29 に「目標半径のすぐ手前に居座る」局所解を誘発したため weight=0 で無効化中。
    """
    ball = env.scene[ball_cfg.name]
    dist = torch.norm(_dribble_target_w(env, command_name) - ball.data.root_pos_w[:, :2], dim=1)
    return torch.clamp(torch.exp(-dist / distance_scale), 0.0, max_reward)


def penalize_ball_clamping(env: ManagerBasedRLEnv, contact_threshold: float = 0.1) -> torch.Tensor:
    """両足が同時にボールに触れている (挟み込んで運んでいる) とき 1。weight は負で使う。"""
    left, right = _ball_contact_forces(env)
    both = (torch.norm(left, dim=1) > contact_threshold) & (torch.norm(right, dim=1) > contact_threshold)
    return both.float()


def impact_kick_reward(
    env: ManagerBasedRLEnv,
    contact_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_foot_link", "right_foot_link"], preserve_order=True
    ),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """接触中の足の速度とボール速度の内積 (xy) を [0, 1] にクランプした値 (キックのインパクトの質)。

    速度がほぼゼロの静的な挟み込みでは発火せず、動的なキック動作だけを後押しする。
    """
    robot = env.scene[asset_cfg.name]
    ball = env.scene[ball_cfg.name]
    ball_vel = ball.data.root_com_vel_w[:, :2]
    foot_vel = robot.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]  # (N, 2 feet, 2)
    reward = torch.zeros(env.num_envs, device=env.device)
    for i, force in enumerate(_ball_contact_forces(env)):
        dot = (foot_vel[:, i] * ball_vel).sum(dim=1)
        reward = reward + torch.where(torch.norm(force, dim=1) > contact_threshold, dot, torch.zeros_like(dot))
    return torch.clamp(reward, 0.0, 1.0)


def ball_trajectory_deviation_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "dribble_target",
    min_speed: float = 0.5,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ボール速度のうち「目標方向に直交する成分」の大きさ [m/s] (横ブレ)。速度 ``min_speed`` 未満では 0。"""
    ball = env.scene[ball_cfg.name]
    to_target = _dribble_target_w(env, command_name) - ball.data.root_pos_w[:, :2]
    to_target = to_target / (torch.norm(to_target, dim=1, keepdim=True) + 1e-6)
    vel = ball.data.root_com_vel_w[:, :2]
    along = (vel * to_target).sum(dim=1, keepdim=True)
    lateral = torch.norm(vel - along * to_target, dim=1)
    fast = torch.norm(vel, dim=1) >= min_speed
    return torch.where(fast, lateral, torch.zeros_like(lateral))


def obstacle_avoidance_penalty(
    env: ManagerBasedRLEnv,
    obstacle_cfgs: list[SceneEntityCfg],
    sigma: float = 0.8,
    obstacle_radius: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """対象 (ロボット / ボール) が障害物に近いほど大きい ``Σ exp(-(d/sigma)^2)`` (d は障害物表面までの xy 距離)。

    衝突半径の外側でも勾配を作る shaping 項。複数の障害物が近いほど合算される。
    障害物の無いレベルでは障害物が遠方に退避しているので実質 0。weight は負で使う。
    """
    pos = env.scene[asset_cfg.name].data.root_pos_w[:, :2]
    total = torch.zeros(env.num_envs, device=env.device)
    for cfg in obstacle_cfgs:
        d = torch.norm(env.scene[cfg.name].data.root_pos_w[:, :2] - pos, dim=1) - obstacle_radius
        total = total + torch.exp(-(d.clamp(min=0.0) / sigma) ** 2)
    return total



def ball_velocity_tracking(
    env: ManagerBasedRLEnv,
    command_name: str = "dribble_target",
    sigma: float = 0.1,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ボールの速度を参照速度に合わせる (2026-11-04、dense_path): exp(-|v_ball - v_ref t|^2 / sigma)。

    v_ref = ボールの位置 (経路上で一番近い点) の参照速度、t = そこでの経路の向き。向きも含めて合わせる
    (横に逸れる速度も誤差になる)。停止点の近くでは v_ref = 0 (ボールを止めて待つ)。それ以外は
    下限 ball_ref_speed_min (終点の近くでは下限なし、2026-11-05)。
    軌道に戻る動作の戻り中は、v_ref = recover_speed、向き = ボール → 目標の点 (ball_vel_dir、2026-11-09)。
    cfg.ball_vel_dir_to_carrot (2026-12-02) なら、戻り中でなくても向き = ボール → 目標の点。
    """
    cmd = env.command_manager.get_term(command_name)
    v = env.scene[ball_cfg.name].data.root_lin_vel_w[:, :2]
    ref = cmd.v_ref_ball.unsqueeze(1) * getattr(cmd, "ball_vel_dir", cmd.path_tangent)
    return torch.exp(-torch.sum((v - ref) ** 2, dim=1) / sigma)


def ball_path_progress(
    env: ManagerBasedRLEnv,
    command_name: str = "dribble_target",
    max_progress_per_step: float | None = 0.02,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """経路に沿ってボールが進んだ距離の 1 ステップ分 [m] (2026-11-05、dense_path、ポテンシャル形式)。

    s = progress × dense_spacing + (ボール - 経路の点) の経路の向きへの射影 (±dense_spacing/2 でクランプ)。
    点が切り替わる中点で s が連続になる。ball_velocity_tracking だけでは歩行モデルからボールを動かし始める
    きっかけがなく、止めて立つ局所解に入った (2026-11-05_08-28-08) ため、前に進むほど得になる項を足す。
    目標の点はボールと一緒に動くので、目標までの距離の減少 (ball_progress_to_target) では代わりにならない。
    """
    s = _ball_path_s(env, command_name, ball_cfg)
    return _potential_progress(env, "_dribble_prev_ball_path_s", -s, max_progress_per_step)


def _ball_path_s(env: ManagerBasedRLEnv, command_name: str, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    """ボールの経路上の位置 s [m] (ball_path_progress の docstring 参照)。"""
    cmd = env.command_manager.get_term(command_name)
    ar = torch.arange(env.num_envs, device=env.device)
    ds = cmd.cfg.dense_spacing
    ball_xy = env.scene[ball_cfg.name].data.root_pos_w[:, :2]
    along = torch.sum((ball_xy - cmd.path_w[ar, cmd.progress]) * cmd.path_tangent, dim=1).clamp(-0.5 * ds, 0.5 * ds)
    return cmd.progress.float() * ds + along


def robot_path_progress(
    env: ManagerBasedRLEnv,
    command_name: str = "dribble_target",
    max_progress_per_step: float | None = 0.02,
    behind_offset: float = 0.3,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ロボットの経路に沿った進み具合の 1 ステップ分 [m] (2026-11-05、dense_path、ポテンシャル形式)。

    距離 = |ロボット - ボールの裏| + ボールから終点までの経路の残り (ボールの裏 = ボール - 経路の向き × behind_offset)。
    robot_progress_to_target (behind_offset 付き、ロボット → ボールの裏 → 目標の道のり) を経路に置き換えたもの。
    ボールに当たる前はボールの裏へ歩くと、当たった後はボールを経路に沿って運ぶと得になる。ボールを追い越すと損。
    ball_velocity_tracking と ball_path_progress だけでは、ボールが動くまで何の後押しもなく、その場足踏みの
    局所解に入った (2026-11-05_13-03-11 で 4318 iteration 成功 0)。
    """
    cmd = env.command_manager.get_term(command_name)
    ball_xy = env.scene[ball_cfg.name].data.root_pos_w[:, :2]
    robot_xy = env.scene[asset_cfg.name].data.root_pos_w[:, :2]
    behind = ball_xy - cmd.path_tangent * behind_offset
    remaining = (cmd.path_n - 1).float() * cmd.cfg.dense_spacing - _ball_path_s(env, command_name, ball_cfg)
    dist = torch.norm(robot_xy - behind, dim=1) + remaining
    return _potential_progress(env, "_dribble_prev_robot_path_dist", dist, max_progress_per_step)


def ball_path_return(
    env: ManagerBasedRLEnv,
    command_name: str = "dribble_target",
    deadband: float = 0.1,
    max_progress_per_step: float | None = 0.02,
) -> torch.Tensor:
    """ボールが経路に近づいた距離の 1 ステップ分 [m] (2026-11-09、軌道に戻る動作、ポテンシャル形式)。

    距離 = max(ボールと経路の距離 - deadband, 0) (経路の距離は WaypointPose2dCommand.path_dist)。
    離れると負、近づくと正で、エピソードの和は始めと終わりの差になるので、外れて戻るのを繰り返しても稼げない。
    ball_path_progress / ball_velocity_tracking は経路の向きしか見ないので、外れたまま進んでも損がなかった。
    """
    cmd = env.command_manager.get_term(command_name)
    d = (cmd.path_dist - deadband).clamp(min=0.0)
    return _potential_progress(env, "_dribble_prev_ball_path_dist", d, max_progress_per_step)


def ball_outward_speed_excess(
    env: ManagerBasedRLEnv,
    command_name: str = "dribble_target",
    threshold: float = 0.15,
    on_path_m: float = 0.05,
    back_m: float = 0.5,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
) -> torch.Tensor:
    """ボールを経路の外へ強く蹴り出した分 [m/s] (2026-11-17、罰として負の重みで使う): max(0, v_out - threshold)。

    model_59997 の L10 の評価: 戻り中に入る瞬間の外向きのボールの速さが 0.1 m/s 未満なら戻れない割合 0.06、
    0.1〜0.2 で 0.11、0.2〜0.4 で 0.27、0.4 以上で 0.51。強く外へ蹴り出した回が失敗の大部分だった。
    横の速度すべてではなく、しきい値を超えた外向きの分だけに罰をかける (細かな位置の修正は妨げない)。

    基準は経路上でボールに一番近い点の接線 (戻り中に止まる progress の点ではない。止まった点を基準にすると
    経路に沿って進む速度まで外向きに数えてしまう)。一番近い点は progress の back_m 後ろから
    progress_search_m 前までの点の中で探す。
    v⊥ = 接線に垂直なボールの速度 (左が正)。横ずれ (左が正) が |横ずれ| >= on_path_m なら v_out = v⊥ × sign(横ずれ)
    (経路へ戻る向きは負になり罰なし)。ほぼ経路上 (|横ずれ| < on_path_m) では v_out = |v⊥|
    (符号だけで決めると、経路の上から横へ蹴り出しても経路をまたぐまで罰がかからないため)。
    """
    cmd = env.command_manager.get_term(command_name)
    n, dev = env.num_envs, env.device
    ar = torch.arange(n, device=dev)
    ds = cmd.cfg.dense_spacing
    last = cmd.path_n - 1
    lo = int(round(back_m / ds))
    hi = int(round(cmd.cfg.progress_search_m / ds))
    cand = cmd.progress.unsqueeze(1) + torch.arange(-lo, hi + 1, device=dev).unsqueeze(0)
    cand = torch.minimum(cand.clamp(min=0), last.unsqueeze(1))
    ball = env.scene[ball_cfg.name]
    b = ball.data.root_pos_w[:, :2]
    dist = torch.norm(cmd.path_w[ar.unsqueeze(1), cand] - b.unsqueeze(1), dim=2)
    k = cand[ar, dist.argmin(1)]
    a = torch.minimum(k, (last - 1).clamp(min=0))
    t = cmd.path_w[ar, a + 1] - cmd.path_w[ar, a]
    t = t / torch.norm(t, dim=1, keepdim=True).clamp(min=1e-6)
    nrm = torch.stack([-t[:, 1], t[:, 0]], dim=1)  # 左向き
    lat = torch.sum((b - cmd.path_w[ar, k]) * nrm, dim=1)
    v_perp = torch.sum(ball.data.root_lin_vel_w[:, :2] * nrm, dim=1)
    v_out = torch.where(lat.abs() < on_path_m, v_perp.abs(), v_perp * torch.sign(lat))
    return (v_out - threshold).clamp(min=0.0)


class ball_offpath_touch_dv(ManagerTermBase):
    """外へずれたボールに触ったステップの、経路に垂直な速度の変化 [m/s] (2026-11-20)。

    model_59997 の診断: 戻りに入ったタッチの 85% は、触る前にボールがすでに経路から 0.15〜0.3 m 外側にあった
    (1000 タッチあたり 61.9、5 cm 未満なら 0.5)。強い蹴り出しより、少しずつ外へずれたボールを戻せないのが原因。
    そこで、触る前の外へのずれ |横ずれ| >= lat_min のときだけ、触ったステップの Δv⊥ を見る。
      mode="out": max(0, Δv_out)        外へ押した分 (負の重みで罰)
      mode="in":  min(max(0, -Δv_out), cap)  内へ戻した分 (正の重みで報酬、1 ステップあたり cap まで)
    Δv_out = (v_now - v_prev) · n × sign(前のステップの横ずれ)。n は経路上でボールに一番近い点の左向きの法線
    (ball_outward_speed_excess と同じ探し方)。
    タッチ = ボールの xy 速度ベクトルの変化の大きさ |Δv| >= touch_dv かつ ボールとロボットの距離 < touch_dist。
    向きだけ変えるタッチも拾うため速さの差ではなくベクトルの差を使う。数ステップ続く接触を拾うため間隔は空けない。
    摩擦で自然に落ちる分は |Δv| が小さいので数えない。push_ball_and_mark で押した直後のステップと、リセット直後は外す。
    戻り中も含める。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        self.prev_v = torch.zeros(n, 2, device=dev)
        self.prev_lat = torch.zeros(n, device=dev)
        self.valid = torch.zeros(n, dtype=torch.bool, device=dev)

    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            self.valid[:] = False
        else:
            self.valid[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str = "dribble_target",
        mode: str = "out",
        lat_min: float = 0.15,
        touch_dv: float = 0.08,
        touch_dist: float = 0.6,
        cap: float = 0.5,
        back_m: float = 0.5,
        ball_cfg: SceneEntityCfg = SceneEntityCfg("soccer_ball"),
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        cmd = env.command_manager.get_term(command_name)
        n, dev = env.num_envs, env.device
        ar = torch.arange(n, device=dev)
        ds = cmd.cfg.dense_spacing
        last = cmd.path_n - 1
        lo = int(round(back_m / ds))
        hi = int(round(cmd.cfg.progress_search_m / ds))
        cand = cmd.progress.unsqueeze(1) + torch.arange(-lo, hi + 1, device=dev).unsqueeze(0)
        cand = torch.minimum(cand.clamp(min=0), last.unsqueeze(1))
        ball = env.scene[ball_cfg.name]
        b = ball.data.root_pos_w[:, :2]
        dist = torch.norm(cmd.path_w[ar.unsqueeze(1), cand] - b.unsqueeze(1), dim=2)
        k = cand[ar, dist.argmin(1)]
        a = torch.minimum(k, (last - 1).clamp(min=0))
        t = cmd.path_w[ar, a + 1] - cmd.path_w[ar, a]
        t = t / torch.norm(t, dim=1, keepdim=True).clamp(min=1e-6)
        nrm = torch.stack([-t[:, 1], t[:, 0]], dim=1)  # 左向き
        lat = torch.sum((b - cmd.path_w[ar, k]) * nrm, dim=1)
        v = ball.data.root_lin_vel_w[:, :2]
        dv = v - self.prev_v
        dv_out = torch.sum(dv * nrm, dim=1) * torch.sign(self.prev_lat)
        rb = torch.norm(b - env.scene[robot_cfg.name].data.root_pos_w[:, :2], dim=1)
        touch = (torch.norm(dv, dim=1) >= touch_dv) & (rb < touch_dist)
        push_step = getattr(env, "_ball_push_step", None)
        pushed = (env.common_step_counter - push_step <= 1) if push_step is not None else torch.zeros_like(touch)
        ok = self.valid & touch & (self.prev_lat.abs() >= lat_min) & ~pushed
        if mode == "out":
            r = dv_out.clamp(min=0.0)
        elif mode == "in":
            r = (-dv_out).clamp(min=0.0, max=cap)
        else:
            raise ValueError(f"ball_offpath_touch_dv: mode は 'out' か 'in' (received {mode})")
        r = torch.where(ok, r, torch.zeros_like(r))
        self.prev_v = v.clone()
        self.prev_lat = lat
        self.valid[:] = True
        return r
