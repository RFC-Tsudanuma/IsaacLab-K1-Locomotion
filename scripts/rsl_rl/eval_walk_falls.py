# 歩行 expert 単体を「固定指令 × 固定摩擦」で回し、転倒率と到達速度を測る (2026-12-09)。
# 経路追従で v9 土台の転倒が増えた原因の切り分け用 (結果: frozen_policies/best_gating/README.md
# 「地形の不整合」節。凹凸 30% × 高摩擦 × 横移動でだけ model_69437 が転ぶ)。
#
#   uv run eval_walk_falls.py --task Isaac-Velocity-Flat-Stance-Plane-Wide --headless \
#       --num_envs 2048 --steps 750 --terrain heavy --friction 2.0 --checkpoint /abs/model_69437.pt --device cuda:0
import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Walk expert fall rate at fixed command/friction.")
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-Stance-Plane-Wide")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--steps", type=int, default=750, help="指令ごとの step 数 (50 Hz)")
parser.add_argument("--friction", type=float, default=None, help="摩擦を固定 (静/動とも)")
parser.add_argument("--no_push", action="store_true")
parser.add_argument("--terrain", choices=["turf", "heavy"], default=None, help="地形を差し替える (既定 = task の地形)")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import isaaclab_k1_locomotion.tasks  # noqa: F401, E402

# 経路追従で使う高速の横・斜め・後退を中心に (学習分布 x ±2.0 / y ±1.9、|vy|>1.0 は x を絞る)
COMMANDS = [
    ("前 2.0        ", 2.0, 0.0, 0.0),
    ("後 -1.0       ", -1.0, 0.0, 0.0),
    ("後 -2.0       ", -2.0, 0.0, 0.0),
    ("横 1.9        ", 0.0, 1.9, 0.0),
    ("横 1.5        ", 0.0, 1.5, 0.0),
    ("斜め 1.5,0.9  ", 1.5, 0.9, 0.0),
    ("斜め後 -1.5,0.9", -1.5, 0.9, 0.0),
    ("横+旋回 1.5,0.8", 0.0, 1.5, 0.8),
]


def main_loop(env, policy, label, vx, vy, wz, steps):
    raw = env.unwrapped
    robot = raw.scene["robot"]
    cmd_term = raw.command_manager.get_term("base_velocity")
    fixed = torch.tensor([[vx, vy, wz]], device=raw.device).repeat(env.num_envs, 1)
    axis = torch.tensor([vx, vy], device=raw.device)
    norm = float(torch.linalg.norm(axis))
    if norm > 1e-6:
        axis = axis / norm

    fell_once = torch.zeros(env.num_envs, dtype=torch.bool, device=raw.device)
    n_fall = 0
    along, wz_act = [], []
    # reset も inference_mode 内で呼ぶ (外から inference tensor を in-place 更新できない)
    with torch.inference_mode():
        obs, _ = env.reset()
        for step in range(steps):
            cmd_term.vel_command_b[:] = fixed
            if hasattr(cmd_term, "heading_target"):
                cmd_term.heading_target[:] = 0.0
            obs, _, dones, _ = env.step(policy(obs))
            fall = raw.termination_manager.get_term("base_contact")
            n_fall += int(fall.sum())
            fell_once |= fall
            if step >= 50:  # 立ち上がりを除いて速度を平均
                alive = ~dones.bool()
                along.append(float((robot.data.root_lin_vel_b[alive, :2] @ axis).mean()) if norm > 1e-6 else 0.0)
                wz_act.append(float(robot.data.root_ang_vel_b[alive, 2].mean()))
    dt = raw.step_dt
    robot_min = env.num_envs * steps * dt / 60.0
    print(
        f"{label} 転倒 {100.0 * float(fell_once.float().mean()):5.2f} % (初回/env)"
        f"| {n_fall / robot_min:6.3f} 回/robot-min"
        f"| 速度 {sum(along) / max(len(along), 1):+.2f} (指令 {norm:.2f})"
        f"| wz {sum(wz_act) / max(len(wz_act), 1):+.2f}",
        flush=True,
    )


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device
    if args_cli.no_push:
        env_cfg.events.push_robot = None
    if args_cli.friction is not None:
        mu = args_cli.friction
        env_cfg.events.physics_material.params["static_friction_range"] = (mu, mu)
        env_cfg.events.physics_material.params["dynamic_friction_range"] = (mu, mu)
    if args_cli.terrain:
        from isaaclab_k1_locomotion.tasks.manager_based.locomotion import flat_env_cfg as F

        env_cfg.scene.terrain.terrain_generator = {
            "turf": F.PLANE_TURF_TERRAIN_CFG, "heavy": F.PLANE_HEAVY_TERRAIN_CFG}[args_cli.terrain]
    env_cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)
    env_cfg.commands.base_velocity.heading_command = False
    env_cfg.episode_length_s = args_cli.steps * 0.02 + 10.0  # timeout させない (転倒だけで reset)

    resume_path = retrieve_file_path(args_cli.checkpoint)
    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path, load_optimizer=False, map_location=agent_cfg.device)
    policy = runner.get_inference_policy(device=agent_cfg.device)

    print(f"\n=== {resume_path}  terrain={args_cli.terrain}  μ={args_cli.friction}  envs={env.num_envs}  "
          f"{args_cli.steps} step  push={'off' if args_cli.no_push else 'on'} ===", flush=True)
    for label, vx, vy, wz in COMMANDS:
        main_loop(env, policy, label, vx, vy, wz, args_cli.steps)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
