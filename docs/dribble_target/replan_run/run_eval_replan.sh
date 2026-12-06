#!/bin/bash
# checkpoint を作り直す形で評価する (L10 の曲線だけ / 折れ線だけ)。リポジトリの直下で実行する。
# 使い方: docs/dribble_target/replan_run/run_eval_replan.sh <checkpoint.pt> <出力名> [出力フォルダ]
# 1 本 約 9 分 (512 環境・9000 ステップ)。Isaac は同時に 1 つだけ動かすこと。
set -e
CK=$(realpath "$1"); NAME=$2
cd "$(dirname "$0")/../../.."
PY=${PY:-/workspace/isaaclab/_isaac_sim/python.sh}
T=docs/dribble_target/replan_run/tools
OUT=${3:-docs/dribble_target/replan_run/results}
for kind in curve poly; do
  prob=0; [ "$kind" = poly ] && prob=1
  $PY $T/diag_offpath.py --checkpoint "$CK" --recover train --start stand --no_stops --replan --planner_prob $prob \
    --num_envs 512 --steps 9000 --output "$OUT/${NAME}_${kind}.json" || echo "exit $? (Isaac は終了時に止まることがある。JSON ができていれば OK)"
done
