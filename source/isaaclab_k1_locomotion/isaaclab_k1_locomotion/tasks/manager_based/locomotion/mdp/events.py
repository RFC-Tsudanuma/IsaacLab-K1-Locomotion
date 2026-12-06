# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""K1 専用のイベント関数。"""

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


_PHASE_FREQ_ATTR = "_phase_freq_per_env"
_PHASE_FREQ_OFFSET_ATTR = "_phase_freq_offset_per_env"
_GAIT_PHASE_ATTR = "_gait_phase_left"
_GAIT_PHASE_STEP_ATTR = "_gait_phase_last_step"


def randomize_phase_freq(
    env: "ManagerBasedEnv",
    env_ids: torch.Tensor | None,
    base_phase_freq: float,
    offset_range: tuple[float, float] = (-0.1, 0.1),
):
    """環境毎の歩行周波数を ``base_phase_freq + uniform(offset_range)`` でランダム化する。

    結果は ``env._phase_freq_per_env`` (shape ``[num_envs]``) に保持し、
    位相を扱う観測/報酬関数 (``phase_obs``, ``feet_phase``, ``foot_clearance_ji_pen`` 等)
    から :func:`get_phase_freq` 経由で参照する。
    """
    base = float(base_phase_freq)

    buf: torch.Tensor | None = getattr(env, _PHASE_FREQ_ATTR, None)
    if buf is None:
        buf = torch.full((env.num_envs,), base, device=env.device)
        setattr(env, _PHASE_FREQ_ATTR, buf)

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)

    low, high = float(offset_range[0]), float(offset_range[1])
    offsets = torch.empty(env_ids.numel(), device=env.device).uniform_(low, high)
    buf[env_ids] = base + offsets


def get_phase_freq(env: "ManagerBasedEnv", default: float) -> "float | torch.Tensor":
    """環境毎にランダム化された位相周波数があればそれを、無ければスカラー ``default`` を返す。"""
    val = getattr(env, _PHASE_FREQ_ATTR, None)
    if val is None:
        return default
    return val


def randomize_phase_freq_offset(
    env: "ManagerBasedEnv",
    env_ids: torch.Tensor | None,
    offset_range: tuple[float, float] = (-0.05, 0.05),
):
    """コマンド依存の基本周波数に加算する per-env オフセット [Hz] をランダム化する。

    結果は ``env._phase_freq_offset_per_env`` (shape ``[num_envs]``) に保持し、
    :func:`compute_cmd_phase_freq` が基本周波数 (速度コマンド依存) に自動で加算する。
    """
    buf: torch.Tensor | None = getattr(env, _PHASE_FREQ_OFFSET_ATTR, None)
    if buf is None:
        buf = torch.zeros(env.num_envs, device=env.device)
        setattr(env, _PHASE_FREQ_OFFSET_ATTR, buf)

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)

    low, high = float(offset_range[0]), float(offset_range[1])
    buf[env_ids] = torch.empty(env_ids.numel(), device=env.device).uniform_(low, high)


def compute_cmd_phase_freq(
    env: "ManagerBasedEnv",
    command_name: str = "base_velocity",
    low_speed: float = 1.0,
    high_speed: float = 1.8,
    low_freq: float = 1.5,
    high_freq: float = 2.0,
    lateral_low: float = 0.5,
    lateral_gain: float = 0.0,
    forward_low: float = 1.5,
    forward_gain: float = 0.0,
) -> torch.Tensor:
    """速度コマンドに応じた per-env 歩行周波数 [Hz] を返す。

    ``lateral_gain`` > 0 のとき、横速度指令 |vy| が ``lateral_low`` を超えた分に比例した
    加算を作る (横移動は 1 周期の移動量が足の開き幅で頭打ちになるため、歩数で稼ぐ)。
    ``forward_gain`` > 0 のとき、前後指令 |vx| が ``forward_low`` を超えた分でも同様の
    加算を作る (2026-12-06: 斜め指令が横加算をもらって純前進より速くなる搾取の対策 +
    前進の高速化)。2 つの加算は**足さずに max 合成**する — 単純加算だと斜め指令が
    両方をもらって再び最速になるため。既定 0.0 で無効。
    デプロイ側の cmd_phase_freq() も同じ式にすること。

    線速度コマンドのノルム ``s = ||cmd_xy||`` に対して:
      - ``s <= low_speed`` では ``low_freq`` で固定
      - ``s > low_speed`` では ``high_speed`` で ``high_freq`` になる傾きで線形増加
        (``high_speed`` 超もクランプせず同じ傾きで外挿する)
    :func:`randomize_phase_freq_offset` が設定した per-env オフセットがあれば加算する。
    """
    cmd = env.command_manager.get_command(command_name)
    speed = torch.norm(cmd[:, :2], dim=1)
    slope = (high_freq - low_freq) / (high_speed - low_speed)
    freq = low_freq + torch.clamp(speed - low_speed, min=0.0) * slope
    if lateral_gain != 0.0 or forward_gain != 0.0:
        lat = torch.clamp(cmd[:, 1].abs() - lateral_low, min=0.0) * lateral_gain
        fwd = torch.clamp(cmd[:, 0].abs() - forward_low, min=0.0) * forward_gain
        freq = freq + torch.maximum(lat, fwd)
    offset = getattr(env, _PHASE_FREQ_OFFSET_ATTR, None)
    if offset is not None:
        freq = freq + offset
    return freq


def get_gait_phase(
    env: "ManagerBasedEnv",
    command_name: str = "base_velocity",
    low_speed: float = 1.0,
    high_speed: float = 1.8,
    low_freq: float = 1.5,
    high_freq: float = 2.0,
    lateral_low: float = 0.5,
    lateral_gain: float = 0.0,
    forward_low: float = 1.5,
    forward_gain: float = 0.0,
) -> torch.Tensor:
    """左足の歩行位相 [rad, 0..2π) を返す (右足は +π)。

    周波数がコマンドに応じて時間変化するため、``2π f t`` の直接計算ではなく
    毎ステップ ``2π f(cmd) dt`` を積分して位相の連続性を保つ (コマンド再サンプル時に
    位相が飛ぶと接地スケジュールが突然変わり学習を乱すため)。

    実装ノート:
      - 1 ステップ内では reward → obs の順に複数回呼ばれるので、``common_step_counter``
        が進んだ最初の呼び出しでのみ積分を進める。
      - IsaacLab のステップ順序は「episode_length_buf 更新 → reward → reset → obs」なので、
        読み出し時に ``episode_length_buf == 0`` の env (リセット直後) を 0 に戻せば、
        reward は旧エピソードの位相を、reset 後の obs は位相 0 を見る。
    """
    phase: torch.Tensor | None = getattr(env, _GAIT_PHASE_ATTR, None)
    if phase is None:
        phase = torch.zeros(env.num_envs, device=env.device)
        setattr(env, _GAIT_PHASE_ATTR, phase)
        setattr(env, _GAIT_PHASE_STEP_ATTR, int(env.common_step_counter))
    step = int(env.common_step_counter)
    if getattr(env, _GAIT_PHASE_STEP_ATTR) != step:
        freq = compute_cmd_phase_freq(
            env, command_name, low_speed, high_speed, low_freq, high_freq,
            lateral_low, lateral_gain, forward_low, forward_gain
        )
        phase.add_(2.0 * math.pi * freq * env.step_dt).remainder_(2.0 * math.pi)
        setattr(env, _GAIT_PHASE_STEP_ATTR, step)
    # リセット直後の env は位相 0 からエピソードを開始する
    phase[env.episode_length_buf == 0] = 0.0
    return phase


def randomize_rigid_body_inertia(
    env: "ManagerBasedEnv",
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    inertia_distribution_params: tuple[float, float] = (0.7, 1.3),
):
    """各リンクの慣性テンソルをリンク毎の一様乱数倍でスケールする (startup 専用)。

    IsaacLab 標準には質量と独立な慣性ランダム化がないため自作。
    「現在の」慣性値に倍率を掛けるので、``randomize_rigid_body_mass``
    (recompute_inertia=True: 慣性 = default × 質量比) の **後** に実行すれば
    質量ランダム化と合成される (最終慣性 = default × 質量比 × 本倍率)。
    テンソル全成分に同一スカラを掛けるため正定値性は保たれる。

    Note:
        現在値に累積で掛かるため mode="startup" (1回のみ) でしか使わないこと。
        reset モードで使うと呼ばれる度に縮小/拡大が複利で効いてしまう。
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    inertias = asset.root_physx_view.get_inertias()  # (E, B, 9), CPU
    lo, hi = float(inertia_distribution_params[0]), float(inertia_distribution_params[1])
    ratios = torch.empty((env_ids.numel(), body_ids.numel(), 1)).uniform_(lo, hi)
    inertias[env_ids[:, None], body_ids] = inertias[env_ids[:, None], body_ids] * ratios
    asset.root_physx_view.set_inertias(inertias, env_ids)


def reset_prev_high_action(
    env: "ManagerBasedEnv",
    env_ids: torch.Tensor | None,
):
    """リセットされた env の ``_prev_high_action`` バッファを 0 にする。

    バッファ実体は ``HierarchicalVecEnvWrapper`` が用意するので、本関数は無ければ
    no-op で返す。Observation 計算は ``_reset_idx`` の後に走るので、ここで 0 化
    しておけば新エピソード最初の観測 ``last_high_action`` も 0 になる。
    """
    buf = getattr(env, "_prev_high_action", None)
    if buf is None:
        return
    if env_ids is None:
        buf.zero_()
        return
    buf[env_ids] = 0.0


__all__ = [
    "randomize_phase_freq",
    "get_phase_freq",
    "randomize_phase_freq_offset",
    "compute_cmd_phase_freq",
    "get_gait_phase",
    "randomize_rigid_body_inertia",
    "reset_prev_high_action",
]


from isaaclab.envs.mdp.events import randomize_rigid_body_material as _randomize_rigid_body_material


class randomize_floor_friction(_randomize_rigid_body_material):
    """摩擦 DR の床寄り版 (2026-11-19)。標準の randomize_rigid_body_material との違い:

    * ``per_env``: 摩擦を shape ごとでなく env ごとに 1 つ引く。標準版は足ごと・shape ごとに
      独立に引くので「両足とも滑る床」がほとんど出ない (U(0.3, 3.0) で両足 μ<0.4 は 0.1 %)。
    * ``log_uniform``: 一様でなく対数一様に引く。低摩擦側が厚くなる
      (0.3〜3.0 で μ<0.5 が 7 % → 22 %)。

    どちらも False なら標準版と同じ挙動。
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.params.get("log_uniform", False):
            for i, key in enumerate(("static_friction_range", "dynamic_friction_range")):
                lo, hi = cfg.params[key]
                t = (self.material_buckets[:, i] - lo) / max(hi - lo, 1e-9)
                self.material_buckets[:, i] = lo * (hi / lo) ** t
            if cfg.params.get("make_consistent", False):
                self.material_buckets[:, 1] = torch.min(self.material_buckets[:, 0], self.material_buckets[:, 1])

        q = torch.quantile(self.material_buckets[:, 0], torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
        print(f"[randomize_floor_friction] per_env={cfg.params.get('per_env', False)} static μ quantiles 0/25/50/75/100 %: {[round(x, 2) for x in q.tolist()]}")

    def __call__(self, env, env_ids, static_friction_range, dynamic_friction_range, restitution_range,
                 num_buckets, asset_cfg, make_consistent=False, per_env=False, log_uniform=False):
        if not per_env:
            return super().__call__(env, env_ids, static_friction_range, dynamic_friction_range,
                                    restitution_range, num_buckets, asset_cfg, make_consistent)
        env_ids = torch.arange(env.scene.num_envs, device="cpu") if env_ids is None else env_ids.cpu()
        materials = self.asset.root_physx_view.get_material_properties()
        sample = self.material_buckets[torch.randint(0, num_buckets, (len(env_ids),))][:, None, :]
        if self.num_shapes_per_body is None:
            materials[env_ids] = sample
        else:
            for body_id in self.asset_cfg.body_ids:
                start = sum(self.num_shapes_per_body[:body_id])
                materials[env_ids, start : start + self.num_shapes_per_body[body_id]] = sample
        self.asset.root_physx_view.set_material_properties(materials, env_ids)
