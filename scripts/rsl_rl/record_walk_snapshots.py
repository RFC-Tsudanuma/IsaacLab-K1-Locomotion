"""推論側の歩行モデル (k1_gating_walk_turn_*.onnx、mode 0) で K1 を歩かせ、ドリブルを始める状態を記録する (2026-11-14)。

ドリブルの学習の一部のエピソードを「歩いている途中」から始めるため (mdp/events.reset_from_walk_snapshots)。
環境はドリブルの Stage2 と同じ (ロボット・アクチュエータ・ドメインランダム化・地形)。ボールは遠くに置く。

歩行モデルの観測は推論側の仕様どおりに作る:
  [0:3] 角速度 (body)、[3:6] 重力 (body)、[6:9] 指令 vx, vy, wz、[9:21] 関節角 - 既定、[21:33] 関節角速度、
  [33:45] 前回の行動、[45:49] sin φ, cos φ, sin(φ+π), cos(φ+π)。履歴 100 フレーム (始まりは最初のフレームで埋める)。
  位相の周波数 f = 1.8 + max(0, |(vx, vy)| - 1.0) * 0.25。|指令| < 0.1 になったら、1 周以上歩いた後の次の φ = 0 で止まり、
  止まっている間は位相の 4 つを 0 にする。

指令は 1.5〜4 秒ごとに引き直す: 止まる 20%、ボールへ近づく動き 50% (前 0.1〜0.6 m/s、横 ±0.2、旋回 ±0.6)、
そのほか 30% (前 -0.3〜1.0、横 ±0.5、旋回 ±1.0)。

記録するもの (エピソードの始まりの 2 秒は除く、5 ステップごと): 高さ (env の原点から)、傾き (向きを除いた姿勢)、
並進・回転の速度 (向きの座標系)、全関節の角度・角速度、前回の行動 (歩行の最後の出力)、位相 φ と歩いているか、指令。
転倒の直前 1 秒の状態は捨てる。

    ./_isaac_sim/python.sh scripts/rsl_rl/record_walk_snapshots.py --output logs/rsl_rl/k1_dribble_target/walk_snapshots/walk_snapshots.pt
"""

from __future__ import annotations

import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument(
    "--onnx",
    default="docs/dribble_target/walk_policy/k1_gating_walk_turn_2026-11-01_v4_5897.onnx",
)
parser.add_argument("--output", required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--every", type=int, default=5, help="何ステップごとに記録するか")
parser.add_argument("--seed", type=int, default=11)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.envs.mdp as base_mdp  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.managers import TerminationTermCfg as DoneTerm  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import isaaclab_k1_locomotion.tasks  # noqa: E402, F401
from isaaclab_k1_locomotion.tasks.manager_based.dribble_target.velocity_env_cfg import JOINT_NAMES_K1  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gating_walk_policy import GatingWalkPolicy  # noqa: E402

TASK = "Isaac-Velocity-Flat-K1-Dribble-Target-v0"
DT_HIST = 100
WARMUP_STEPS = 100  # エピソードの始まりの 2 秒は記録しない
FALL_DROP_STEPS = 50  # 転倒の直前 1 秒は捨てる

cfg = parse_env_cfg(TASK, num_envs=args.num_envs)
cfg.seed = args.seed
cfg.commands.dribble_target.debug_vis = False
cfg.curriculum.dribble_target_range = None
cfg.events.push_ball = None
cfg.events.reset_from_walk = None
# ボールは後ろ 10 m に置く (env どうしの衝突はないので、自分のロボットからだけ離せばよい)
cfg.events.reset_ball.params["pose_range"]["x"] = (-10.4, -10.2)
# 終了は転倒と 15 秒の時間切れだけ
cfg.episode_length_s = 15.0
for name in ("ball_too_far", "ball_reached_target", "off_path_dribble"):
    setattr(cfg.terminations, name, None)
cfg.terminations.time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
cfg.rewards.termination_penalty.params = {"term_keys": ["base_contact", "base_height"]}

env = gym.make(TASK, cfg=cfg).unwrapped
dev = env.device
robot = env.scene["robot"]
leg_ids, leg_names = robot.find_joints(JOINT_NAMES_K1, preserve_order=True)
assert list(leg_names) == JOINT_NAMES_K1
default_leg = robot.data.default_joint_pos[:, leg_ids]
print("[record] 既定の関節角 (脚):", [round(float(x), 3) for x in default_leg[0]])
expect = torch.tensor([-0.26, 0.0, 0.0, 0.52, -0.26, 0.0] * 2, device=dev)
assert torch.allclose(default_leg[0], expect, atol=1e-4), "推論側の default_joint_pos と違う"

pol = GatingWalkPolicy(args.onnx, device=dev)
B, dt = env.num_envs, env.step_dt
mode0 = torch.zeros(B, 1, device=dev)
TWO_PI = 2.0 * math.pi


def sample_cmd(ids: torch.Tensor):
    k = len(ids)
    u = torch.rand(k, device=dev)
    c = torch.zeros(k, 3, device=dev)
    ap = (u >= 0.2) & (u < 0.7)
    ge = u >= 0.7

    def U(lo, hi, m):
        return torch.empty(int(m.sum()), device=dev).uniform_(lo, hi)

    c[ap, 0], c[ap, 1], c[ap, 2] = U(0.1, 0.6, ap), U(-0.2, 0.2, ap), U(-0.6, 0.6, ap)
    c[ge, 0], c[ge, 1], c[ge, 2] = U(-0.3, 1.0, ge), U(-0.5, 0.5, ge), U(-1.0, 1.0, ge)
    cmd[ids] = c
    seg_left[ids] = torch.empty(k, device=dev).uniform_(1.5, 4.0)


cmd = torch.zeros(B, 3, device=dev)
seg_left = torch.zeros(B, device=dev)
hist = torch.zeros(B, DT_HIST, 49, device=dev)
fresh = torch.ones(B, dtype=torch.bool, device=dev)
last_act = torch.zeros(B, 12, device=dev)
phi = torch.zeros(B, device=dev)
walking = torch.zeros(B, dtype=torch.bool, device=dev)
walked = torch.zeros(B, device=dev)
ep_step = torch.zeros(B, dtype=torch.long, device=dev)

rows: dict[str, list] = {k: [] for k in ("height", "tilt_quat", "lin_vel_h", "ang_vel_h", "joint_pos", "joint_vel", "last_action", "phase", "walking", "cmd", "env", "step")}
falls: list[tuple[int, int]] = []

env.reset()
sample_cmd(torch.arange(B, device=dev))
with torch.no_grad():
    for step in range(args.steps):
        # 指令の引き直し
        seg_left -= dt
        re = torch.nonzero(seg_left <= 0.0).flatten()
        if len(re) > 0:
            sample_cmd(re)
        # 歩き始め
        cn = torch.norm(cmd, dim=1)
        start = (~walking) & (cn >= 0.1)
        phi[start] = 0.0
        walked[start] = 0.0
        walking |= start
        # 観測
        ph = torch.stack([torch.sin(phi), torch.cos(phi), torch.sin(phi + math.pi), torch.cos(phi + math.pi)], 1)
        ph = torch.where(walking.unsqueeze(1), ph, torch.zeros_like(ph))
        frame = torch.cat(
            [
                robot.data.root_ang_vel_b,
                robot.data.projected_gravity_b,
                cmd,
                robot.data.joint_pos[:, leg_ids] - default_leg,
                robot.data.joint_vel[:, leg_ids],
                last_act,
                ph,
            ],
            1,
        )
        hist = torch.where(fresh.view(B, 1, 1), frame.unsqueeze(1).expand(B, DT_HIST, 49), torch.cat([hist[:, 1:], frame.unsqueeze(1)], 1))
        fresh[:] = False
        act, _ = pol(cmd, hist, mode0)
        _, _, term, trunc, _ = env.step(act)
        last_act = act.clone()
        ep_step += 1
        # 位相を進める (止まる規則つき)
        f = 1.8 + torch.clamp(torch.norm(cmd[:, :2], dim=1) - 1.0, min=0.0) * 0.25
        nphi = phi + TWO_PI * f * dt
        walked = torch.where(walking, walked + TWO_PI * f * dt, walked)
        cn = torch.norm(cmd, dim=1)
        stop = walking & (cn < 0.1) & (walked >= TWO_PI) & (nphi >= TWO_PI)
        phi = torch.where(walking, torch.remainder(nphi, TWO_PI), torch.zeros_like(phi))
        phi[stop] = 0.0
        walking &= ~stop

        done = term | trunc
        for e in torch.nonzero(term & ~trunc).flatten().tolist():
            falls.append((e, step))
        # 記録 (リセットされていない env だけ)
        if step % args.every == 0:
            sel = torch.nonzero((~done) & (ep_step >= WARMUP_STEPS)).flatten()
            if len(sel) > 0:
                q = robot.data.root_quat_w[sel]
                yq_inv = math_utils.quat_conjugate(math_utils.yaw_quat(q))
                rows["height"].append((robot.data.root_pos_w[sel, 2] - env.scene.env_origins[sel, 2]).cpu())
                rows["tilt_quat"].append(math_utils.quat_mul(yq_inv, q).cpu())
                rows["lin_vel_h"].append(math_utils.quat_apply(yq_inv, robot.data.root_lin_vel_w[sel]).cpu())
                rows["ang_vel_h"].append(math_utils.quat_apply(yq_inv, robot.data.root_ang_vel_w[sel]).cpu())
                rows["joint_pos"].append(robot.data.joint_pos[sel].cpu())
                rows["joint_vel"].append(robot.data.joint_vel[sel].cpu())
                rows["last_action"].append(last_act[sel].cpu())
                rows["phase"].append(phi[sel].cpu())
                rows["walking"].append(walking[sel].cpu())
                rows["cmd"].append(cmd[sel].cpu())
                rows["env"].append(sel.cpu())
                rows["step"].append(torch.full((len(sel),), step, dtype=torch.long))
        # リセットされた env は歩行の内部状態も最初から
        if done.any():
            fresh |= done
            last_act[done] = 0.0
            phi[done] = 0.0
            walking[done] = False
            walked[done] = 0.0
            ep_step[done] = 0
            sample_cmd(torch.nonzero(done).flatten())
        if step % 500 == 0:
            print(f"[record] step {step}/{args.steps}、転倒 {len(falls)}", flush=True)

data = {k: torch.cat(v) for k, v in rows.items()}
# 転倒の直前 1 秒を捨てる
keep = torch.ones(len(data["env"]), dtype=torch.bool)
if falls:
    fe = np.array(falls)
    env_np, step_np = data["env"].numpy(), data["step"].numpy()
    for e in np.unique(fe[:, 0]):
        fs = np.sort(fe[fe[:, 0] == e, 1])
        m = env_np == e
        idx = np.searchsorted(fs, step_np[m], side="left")  # その記録以後で最初の転倒
        nxt = np.where(idx < len(fs), fs[np.minimum(idx, len(fs) - 1)], 10**9)
        bad = (nxt - step_np[m]) <= FALL_DROP_STEPS
        km = keep.numpy()
        km[np.nonzero(m)[0][bad]] = False
        keep = torch.from_numpy(km)
out = {k: v[keep] for k, v in data.items() if k not in ("env", "step")}
out["joint_names"] = list(robot.joint_names)
out["source_onnx"] = os.path.basename(args.onnx)
os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
torch.save(out, args.output)

n = len(out["height"])
v = out["lin_vel_h"]
w = out["ang_vel_h"][:, 2]
print(f"[record] 記録 {len(keep)}、転倒の直前で捨てた {int((~keep).sum())}、残り {n} → {args.output}")
print(f"[record] 転倒 {len(falls)} 回 ({args.num_envs} env × {args.steps} ステップ)")
print(f"[record] 歩いている {float(out['walking'].float().mean()):.3f}")
for name, x in (("前の速さ vx", v[:, 0]), ("横の速さ vy", v[:, 1]), ("旋回 wz", w), ("高さ", out["height"])):
    qs = torch.quantile(x, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95]))
    print(f"[record] {name}: 5/25/50/75/95% = " + " / ".join(f"{float(a):.2f}" for a in qs))
app.close()
