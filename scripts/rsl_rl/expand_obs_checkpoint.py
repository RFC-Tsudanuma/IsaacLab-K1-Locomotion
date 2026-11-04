"""HistoryActorCritic の checkpoint に、観測の項を末尾に足した形の重みを作る (2026-11-04、ref_speed の追加)。

足した項の入力につながる重みは 0 にするので、変換直後の actor / critic の出力は元と同じ
(足した項の値によらない)。足した項は 3 か所に入る:

* CNN の 1 層目 (cnn.0.weight): 入力チャネルを末尾に add 個足す (重み 0)
* MLP の 1 層目 (mlp.0.weight): 直近 mlp_history_steps ステップの部分の末尾に add × mlp_history_steps 列を足す (重み 0)
* 観測の正規化 (*_obs_normalizer): 履歴の末尾に add × history_length 次元を足す (mean 0、var / std 1)。
  actor 側は学習の開始時に train.py --reestimate_obs_norm_terms ref_speed で今の環境の値に置き換える。

optimizer の状態は形が変わるので落とす (train.py はそのとき optimizer を読まない)。iteration 数はそのまま。
同じ名前の _curriculum.json (dribble_target_range の状態) があれば、新しい名前でコピーする。

使い方:
    python.sh scripts/rsl_rl/expand_obs_checkpoint.py --input .../model_79990.pt --output .../model_79990_refspeed.pt
"""

import argparse
import os
import shutil

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--add", type=int, default=1, help="足す次元 (1 ステップ分)")
parser.add_argument("--command_dim", type=int, default=3)
parser.add_argument("--history_length", type=int, default=100)
parser.add_argument("--mlp_history_steps", type=int, default=4)
args = parser.parse_args()

ckpt = torch.load(args.input, map_location="cpu", weights_only=False)
msd = ckpt["model_state_dict"]
add, h, k, cdim = args.add, args.history_length, args.mlp_history_steps, args.command_dim

for net in ("actor", "critic"):
    conv = msd[f"{net}.cnn.0.weight"]  # (out, step_dim, kernel)
    step_dim = conv.shape[1]
    msd[f"{net}.cnn.0.weight"] = torch.cat([conv, torch.zeros(conv.shape[0], add, conv.shape[2], dtype=conv.dtype)], 1)
    lin = msd[f"{net}.mlp.0.weight"]  # (hidden, command + step_dim * k + cnn_out)
    cut = cdim + step_dim * k
    msd[f"{net}.mlp.0.weight"] = torch.cat([lin[:, :cut], torch.zeros(lin.shape[0], add * k, dtype=lin.dtype), lin[:, cut:]], 1)
    norm = f"{net}_obs_normalizer"
    if f"{norm}._mean" in msd:
        assert msd[f"{norm}._mean"].shape[1] == cdim + step_dim * h, (net, msd[f"{norm}._mean"].shape, step_dim)
        for name, fill in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
            t = msd[f"{norm}.{name}"]
            msd[f"{norm}.{name}"] = torch.cat([t, torch.full((t.shape[0], add * h), fill, dtype=t.dtype)], 1)
    print(f"{net}: 1 ステップ {step_dim} → {step_dim + add} 次元, mlp.0 の入力 {lin.shape[1]} → {msd[f'{net}.mlp.0.weight'].shape[1]}")

ckpt.pop("optimizer_state_dict", None)
os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
torch.save(ckpt, args.output)
print(f"保存: {args.output} (iteration {ckpt['iter']}、optimizer の状態なし)")
src_cur = os.path.splitext(args.input)[0] + "_curriculum.json"
if os.path.exists(src_cur):
    dst_cur = os.path.splitext(args.output)[0] + "_curriculum.json"
    shutil.copy(src_cur, dst_cur)
    print(f"カリキュラムの状態もコピー: {dst_cur}")
