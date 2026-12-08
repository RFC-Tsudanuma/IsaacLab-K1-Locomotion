# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Velocity-Rough-K1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:K1RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1RoughPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-K1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:K1RoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1RoughPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Flat-K1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:K1FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1FlatPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Flat-Standing",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:K1FlatEnvLearnStandingCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1FlatPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Flat-AngTracking",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:K1FlatImproveAngTrackingCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1FlatPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Flat-K1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:K1FlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1FlatPPORunnerCfg",
    },
)

# 不整地 (最大起伏 0.1 / 0.2 / 0.3 m)。平地と同じトルク制御・観測次元なので平地 checkpoint から追加学習可能。
for _height_cm in (10, 20, 30):
    gym.register(
        id=f"Isaac-Velocity-Uneven{_height_cm}cm-K1-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.uneven_env_cfg:K1Uneven{_height_cm}cmEnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1UnevenPPORunnerCfg",
        },
    )
    gym.register(
        id=f"Isaac-Velocity-Uneven{_height_cm}cm-K1-Play-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.uneven_env_cfg:K1Uneven{_height_cm}cmEnvCfg_PLAY",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1UnevenPPORunnerCfg",
        },
    )

# 最大起伏 0.2 / 0.3 m・前後目標速度 0.0〜0.4 m/s (検証用)
for _height_cm in (20, 30):
    gym.register(
        id=f"Isaac-Velocity-Uneven{_height_cm}cm-Vx04-K1-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.uneven_env_cfg:K1Uneven{_height_cm}cmVx04EnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1UnevenPPORunnerCfg",
        },
    )
    gym.register(
        id=f"Isaac-Velocity-Uneven{_height_cm}cm-Vx04-K1-Play-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.uneven_env_cfg:K1Uneven{_height_cm}cmVx04EnvCfg_PLAY",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1UnevenPPORunnerCfg",
        },
    )

# Vx04 + 前進指令中の静止/その場旋回を罰する報酬 (地形・指令範囲は Vx04 と同一の比較用)
for _height_cm in (20, 30):
    for _suffix, _cfg_suffix in (("", ""), ("-Play", "_PLAY")):
        gym.register(
            id=f"Isaac-Velocity-Uneven{_height_cm}cm-Vx04-NoStall-K1{_suffix}-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.uneven_env_cfg:K1Uneven{_height_cm}cmVx04NoStallEnvCfg{_cfg_suffix}",
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1UnevenPPORunnerCfg",
            },
        )

# 最大起伏 0.1 / 0.3 m + 足元の地形高さ観測 (RayCaster)。観測次元が平地と異なるためスクラッチ学習用。
for _height_cm in (10, 30):
    gym.register(
        id=f"Isaac-Velocity-Uneven{_height_cm}cm-Scan-K1-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.uneven_env_cfg:K1Uneven{_height_cm}cmScanEnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1UnevenPPORunnerCfg",
        },
    )
    gym.register(
        id=f"Isaac-Velocity-Uneven{_height_cm}cm-Scan-K1-Play-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.uneven_env_cfg:K1Uneven{_height_cm}cmScanEnvCfg_PLAY",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1UnevenPPORunnerCfg",
        },
    )

gym.register(
    id="Isaac-RightKick-Flat",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kick_env_cfg:RightKickEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_kick:K1FlatPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-LeftKick-Flat",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kick_env_cfg:LeftKickEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_kick:K1FlatPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Dribble-K1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dribble_env_cfg:K1DribbleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_dribble:K1DribblePPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Dribble-K1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dribble_env_cfg:K1DribbleEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg_dribble:K1DribblePPORunnerCfg",
    },
)