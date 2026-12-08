"""融合ゲート ONNX の mode 別出力を単体 expert ONNX と突き合わせる (2026-12-09)。

実際に歩いている env の観測履歴 (C++ と同じフレーム形式) を使う。乱数入力ではゲートの
w が飽和して意味のある比較にならないため (旧 README の「mode=1 は未実施」の理由)。

  mode=0 の出力 == best_walk/policy.onnx   (w ≈ 0 のとき)
  mode=1 の出力 == best_turn/policy.onnx   (w ≈ 1 のとき)

例::

    uv run check_gating_onnx.py --headless --num_envs 8 \\
        --checkpoint /abs/frozen_policies/best_gating/model_2500.pt \\
        --onnx /abs/frozen_policies/best_gating/gating_2500_walk69437_turn10500.onnx \\
        --walk-onnx /abs/frozen_policies/best_walk/policy.onnx \\
        --turn-onnx /abs/frozen_policies/best_turn/policy.onnx
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Fused gating ONNX vs single-expert ONNX parity.")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-Gating-Play")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--steps", type=int, default=150)
parser.add_argument("--warmup", type=int, default=100, help="履歴が歩行で埋まるまでの step 数")
parser.add_argument("--w-tol", type=float, default=1.0e-4, help="w がこの範囲で自モードに飽和したサンプルを単体 expert と比較する")
parser.add_argument("--onnx", type=str, required=True)
parser.add_argument("--walk-onnx", type=str, required=True)
parser.add_argument("--turn-onnx", type=str, required=True)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import isaaclab_k1_locomotion.tasks  # noqa: F401, E402
from isaaclab_k1_locomotion.tasks.manager_based.locomotion.history_layout import (  # noqa: E402
    HISTORY_LENGTH,
    POLICY_TERM_SPECS,
)


def unflatten_history(flat: np.ndarray, history_length: int) -> np.ndarray:
    """項ごと (H × dim) ブロック flatten → (N, H, C) フレーム形式 (exporter の逆変換)。"""
    frames, offset = [], 0
    for _, dim, _ in POLICY_TERM_SPECS:
        size = history_length * dim
        frames.append(flat[:, offset : offset + size].reshape(flat.shape[0], history_length, dim))
        offset += size
    assert offset == flat.shape[1], f"layout 不一致: {offset} != {flat.shape[1]}"
    return np.concatenate(frames, axis=-1)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device
    env_cfg.episode_length_s = 1.0e4  # 計測中にリセットさせない

    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint, load_optimizer=False, map_location=agent_cfg.device)
    policy = runner.alg.policy
    policy.eval()
    act_inference = runner.alg.act_inference  # ゲートは alg 側が混合後のアクションを返す
    H = HISTORY_LENGTH

    sess = ort.InferenceSession(args_cli.onnx, providers=["CPUExecutionProvider"])
    walk = ort.InferenceSession(args_cli.walk_onnx, providers=["CPUExecutionProvider"])
    turn = ort.InferenceSession(args_cli.turn_onnx, providers=["CPUExecutionProvider"])

    # mode -> [全サンプルの max|Δ|, 飽和サンプルの max|Δ|, 飽和サンプル数, 総数]
    stats = {0: [0.0, 0.0, 0, 0], 1: [0.0, 0.0, 0, 0]}
    obs = env.get_observations()
    with torch.inference_mode():
        for step in range(args_cli.steps):
            if step >= args_cli.warmup:
                cmd = obs["command"].cpu().numpy().astype(np.float32)
                modes = obs["expert_mode"].cpu().numpy().reshape(-1).round().astype(int)
                frames = unflatten_history(obs["policy"].cpu().numpy().astype(np.float32), H)
                for i, mode in enumerate(modes):
                    expert = walk if mode == 0 else turn
                    ref = expert.run(None, {"command": cmd[i : i + 1], "obs_history": frames[i : i + 1]})[0]
                    act, w = sess.run(
                        None,
                        {
                            "command": cmd[i : i + 1],
                            "obs_history": frames[i : i + 1],
                            "mode": np.full((1, 1), float(mode), dtype=np.float32),
                        },
                    )
                    d = float(np.abs(act - ref).max())
                    w = float(w.reshape(-1)[0])
                    st = stats[int(mode)]
                    st[0] = max(st[0], d)
                    st[3] += 1
                    if abs(w - float(mode)) < args_cli.w_tol:  # 自モード側に飽和しているサンプル
                        st[1] = max(st[1], d)
                        st[2] += 1
            obs, _, _, _ = env.step(act_inference(obs))

    for mode, name in ((0, "walk"), (1, "turn")):
        d_all, d_sat, n_sat, n = stats[mode]
        print(
            f"[check_gating_onnx] mode={mode} vs best_{name}/policy.onnx: "
            f"max |Δaction| = {d_sat:.3e} (w が {mode} に飽和した {n_sat}/{n} サンプル) / "
            f"{d_all:.3e} (全 {n} サンプル、混合中を含む)"
        )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
