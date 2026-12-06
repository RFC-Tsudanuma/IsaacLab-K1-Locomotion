#!/bin/bash
# コースを作り直す学習 (replan + 折れ線のコース) を 19999 から 40,000 回。リポジトリの直下で実行する。
# 例: nohup docs/dribble_target/replan_run/run_replan.sh > train_replan.log 2>&1 &
set -e
cd "$(dirname "$0")/../../.."
PY=${PY:-/workspace/isaaclab/_isaac_sim/python.sh}
$PY scripts/rsl_rl/train.py --task Isaac-Velocity-Flat-K1-Dribble-Target-v0 --headless --num_envs 2048 \
  agent.algorithm.num_mini_batches=16 --max_iterations 40000 --resume \
  --checkpoint "$(realpath logs/rsl_rl/k1_dribble_target_walk_phase/refspeed_init/model_19999.pt)" \
  --reset_critic \
  --reestimate_obs_norm_terms target_pos_rel,ball_pos_rel,ball_vel,foot_left_ball_pos_rel,foot_right_ball_pos_rel,ref_speed \
  --override_json docs/dribble_target/replan_run/overrides/override_replan.json
