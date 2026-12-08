# best_walk — 歩行の最良ポリシー (平面特化 x ±2.0 / y ±1.9 m/s)

## 現行: model_69437.pt (2026-12-08、人工芝前提 + 前進ケイデンス + パワー仕上げ)

`Isaac-Velocity-Flat-Stance-Plane-Wide` (`K1FlatStancePlaneWideCfg`、既定値 = この世代の学習設定) の成果物。
`policy.onnx` / `policy.pt` / `env.yaml` は model_69437 のもの。旧版 .pt は同梱のまま
(**番号最大が下流から自動で読まれる**)。ゲート・下流方策は model_64440 以前の expert で
学習されているため再学習が要る (WALK_HANDOFF.md E・F 節)。

model_64440 からの変更 (run `2026-12-06_19-44-24` +3000it → `2026-12-08_05-11-05` +800it):

* **地形を人工芝前提に**: 平面 0.9 / 凹凸 10% × 0.5〜2 cm (R9 の凹凸 30% × 1〜4 cm は平面
  デプロイには過剰と判断)。足上げ罰 -150/0.15 → -20/0.07 (すり足防止の床のみ)。
* 摩擦 DR 上限 3.0 → 2.0 (per-env 抽選は維持)。
* **位相周波数に前進加算** (経路追従のカニ歩き搾取対策 + 前進高速化):
  `freq = base(||cmd||) + max(0.5·max(|vx|−1.5, 0), 0.75·max(|vy|−0.5, 0))` (max 合成)。
  **C++ cmd_phase_freq() も同式に要変更。**
* パワー仕上げ: jp -3e-5 × 800it (主学習は -1.5e-5 のまま)。

実測 (μ0.8 グリッド): 前進 2.0→**1.89** / 1.5→1.52 / 横 1.9→**1.68** / 斜め (2,1)→(1.80, 0.82) /
前進 2.0+旋回 1.0→旋回 **0.87** / パワー/速度 64440 比 -8% 相当 / 転倒ほぼ 0。
学習範囲 ±2.0 の外も素直に外挿する (指令 2.2→2.03・転倒 0.5%)。**上位方策は 2.2 指令まで使用可。**
±2.2/±2.4 の学習は外挿に劣るか崩壊するため不採用 (経緯は WALK_HANDOFF / メモリ参照)。
パワー優先の代替候補: jp -4.5e-5 (前進 1.87/-10%、横 1.50 に劣化, run 2026-12-08_10-04-08)、
jp -6e-5 (前進 1.81/-20%, run 2026-12-08_07-55-50)。

---

## (旧) model_64440.pt (2026-11-20、摩擦 DR 拡張 R9。**実機未検証**)

`Isaac-Velocity-Flat-Stance-Plane-Wide` (`K1FlatStancePlaneWideCfg`、既定値 = この学習設定) の成果物。
`policy.onnx` / `policy.pt` / `env.yaml` は model_64440 のもの。model_56444 / 52700 / 52500 は旧版として同梱。
**番号最大が下流 (ゲート・tracking など) から自動で読まれる。** 融合ゲート `best_gating/model_2999.pt` は
model_56444 上で学習したものなので、ゲートと下流方策は再学習が要る (WALK_HANDOFF.md E・F 節)。

model_56444 からの変更 (+7996 it、run `2026-11-19_20-01-03_wideR9_perenv_clearance0.15_w-150`):

* 摩擦 DR を U(0.6, 1.0) → U(0.3, 3.0) にし、床 (env) ごとに 1 つ引く (`randomize_floor_friction`, `per_env`)。
* 振り出し足が低いことへの罰 `feet_swing_clearance` (重み -150、目標 0.15 m)。高摩擦 + 凹凸でのつまずき対策。
* 位相の式・入出力は model_56444 と同じ (C++ の変更なし)。

転倒 [回/台] (前進 2.0 / 横 1.9 / 斜め (2.0, 1.0)、4096 env・15 s): μ3.0 混合地形 0.22 / 0.17 / 0.19 → 0.03 / 0.02 / 0.04、
μ0.8 混合地形 0.10 / 0.01 / 0.08 → 0.00 / 0.00 / 0.02。μ0.3 (512 env・9 s): 前進 2.0 の転倒 0.42 → 0.06、
斜めは 0.28 → 0.17 (残る弱点)。μ0.8 の定常速度はほぼ不変、横・斜めの立ち上がりは 0.3〜0.4 s 遅くなった。
μ0.3 では前進 2.0 指令の実速度 1.40 m/s・立ち上がり 2.4 s。詳細と生データは `scripts/rsl_rl/WALK_HANDOFF.md` L 節、
`scripts/rsl_rl/friction_dr_eval/`。

---

## (旧) model_56444.pt (2026-11-16、横速度拡張。**実機未検証**)

`Isaac-Velocity-Flat-Stance-Plane-Wide` (`K1FlatStancePlaneWideCfg`、既定値 = 最終段の学習設定) の成果物。
`policy.onnx` / `policy.pt` / `env.yaml` は model_56444 のもの。model_52700 / 52500 は旧版として同梱。

**デプロイ時の必須変更 (破ると位相がずれる):** 位相周波数に横加算が入った。

```
freq = 1.8 + max(||cmd_xy|| - 1.0, 0) * 0.25          # 従来どおり (1.8 Hz → 2.0 Hz @1.8 m/s、外挿)
     + max(|vy| - 0.5, 0) * 0.75                      # 追加: 純横 1.9 m/s で ~3.1 Hz
```

C++ 側 `cmd_phase_freq()` (k1_constants_isaaclab.hpp) に同じ式を入れること。入出力の形は不変
(command [1,3] + obs_history [1,100,49] → actions [1,12])。

系譜: model_52700 → 横ケイデンス加算 + 範囲 y ±1.2 → ±1.9 + 粗い追従項 (std 1.0) + 横 |vy|>1.0 のフライト許可
(Y4 → Y4b → Y12 → W2, +3150it) → フライト/滑り仕上げ no_fly 12 / feet_slide -1.5 (P4, +300it)
→ 揺れ仕上げ ang_vel_xy -0.9 / flat_orientation -50 (S2b, +300it)。
run: `scripts/rsl_rl/logs/rsl_rl/k1_flat/2026-11-16_03-49-34_wideS2b_angvel-0.9_ori-50.0`

実測 (measure_stride.py、512 env、指令 → 実速度):

| 指令 | model_52700 | model_56444 | fly% | 滑り m/s |
|---|---|---|---|---|
| 前進 1.0 | 0.98 | 0.95 | 0.1 | 0.20 |
| 前進 2.0 | 1.85 | 1.81 | 1.0 | 0.45 |
| 横 0.9 | 0.66 | 0.74 | 0.2 | 0.15 |
| 横 1.5 | 0.81 | 1.27 | 3.4 | 0.31 |
| 横 1.9 | 0.86 | 1.60 | 9.5 | 0.36 |
| 斜め (前進 2.0, 横 1.0) | (1.14, 0.47) | (1.77, 0.79) | 2.1 | 0.58 |

* 指令領域: |vy| ≤ 1.0 は x ±2.0 全域、それより外は |vx| 上限を |vy|=1.9 で 0.3 m/s まで線形に絞る
  (高速の横移動はほぼ純横 = キーパーのセーブ用途)。x 2.0 と y 1.9 の同時指令は分布外。
* フライト: |vy| ≤ 1.0 は禁止 (no_fly 12)、1.0→1.3 で解除。純横の高速域は両足空中 ~10%。
* 横の追従は指令の 8 割強 (上位が model-free RL なので許容、という 2026-11-15 の判断)。
* 上体: 傾きは model_52700 並み、roll/pitch 角速度は前進 2.0 で 0.42 rad/s (52700 は 0.40)。
* 転倒: 一定指令・2 s ごとの符号反転とも 9 s で 0.05 回/台以下 (地形端からの落下を除く)。
* 未検証: 旋回を伴う指令、実機。学習ログの Episode_Termination/base_height は大半が地形端からの
  落下なので転倒率として読まないこと。

---

以下は model_52700 (2026-11-01) 当時の記述。学習の回し方・注意点は現行でも有効。

# (旧) best_walk — 歩行の最良ポリシー (平面特化 ±2.0 m/s + 省エネ仕上げ)

`Isaac-Velocity-Flat-Stance-Plane-Polish` (`K1FlatStancePlanePolishCfg`) の凍結成果物。
追加学習 (warm-start / finetune) の起点として使うことを想定。

## 来歴

| | |
|---|---|
| 学習 run | `scripts/rsl_rl/logs/rsl_rl/k1_flat/2026-11-01_05-40-42` |
| checkpoint | `model_52700.pt` (上体揺れ低減 finetune +200 iter、膝判定で採用) |
| ONNX | `policy.onnx` (元名 `policy_054042.onnx`) |
| 凍結日 | 2026-11-01 (初版 2026-09-16 = model_52500、同梱のまま) |

系譜 (すべて warm-start の連鎖):

```
model_34995 (±1.5 歩行 + posture/joint_power finetune 済, 2026-08-10_03-07-48)
  → K1FlatStanceCfg      : stance_ratio 0.60 + no_fly 4 (model_41000, 2026-09-04_13-50-47)
  → K1FlatStancePlaneCfg : 平面 0.7 地形 + 摩擦 0.6-1.0 + x±2.0 (model_50999, 2026-09-09_18-32-40)
  → Polish (jp -1.5e-5 + ori -30)              (model_51500, 2026-09-12_01-09-17)
  → Polish + 関節初期角オフセット ±30°          (model_52500, 2026-09-13_04-35-39)
  → 上体揺れ低減 finetune (ang_vel_xy -0.65 / ori -40 / ang_acc -2e-5, +200it)
                                                (model_52700, 本成果物)
```

## 実測値 (measure_stride.py, Isaac 平面分布上)

| 指令 vx | 実速度 | 着地歩幅 | fly% (両足空中率) |
|---|---|---|---|
| 1.0 | 0.99 | 0.224 m | 0.1 |
| 1.5 | 1.48 | 0.296 m | 0.7 |
| 2.0 | **1.87** | 0.335 m | 1.3 |

* 上体の傾き (flat_ori proxy): model_52500 比 **-12%** (実機の揺れ報告を受けた finetune)
* 関節パワー Σ(τ·ω)² 相当: ~15.4k (省エネ仕上げ前 model_50999 の 22236 比 **約 -31%**)
* extreme corner 頑健化済み (prob 0.35 学習)、±30° 初期姿勢オフセット耐性あり
* mujoco で動作確認済みの系譜 (2026-09-11 世代以降、追従は同等を維持)

## インタフェース

歩行ポリシー標準。C++ デプロイ側の変更は不要。

```
入力  command      [1, 3]   (vx, vy, wz)
      obs_history  [1, 100, 49]
出力  actions      [1, 12]
```

位相周波数マッピングは通常版のまま: `||cmd_xy|| ≤ 1.0 m/s → 1.8 Hz`、
1.8 m/s で 2.0 Hz (以降同傾きで外挿)。`k1_constants_isaaclab.hpp` の
(PHASE_FREQ_LOW, PHASE_FREQ_HIGH) = (1.8, 2.0) と整合する。

## 追加学習での使い方

元 run が logs に残っている間はそこから resume するのが簡単:

```bash
uv run torchrun --standalone --nproc_per_node=2 train.py \
    --task <派生タスク> --headless --distributed --num_envs 2048 \
    --resume --load_run 2026-09-13_04-35-39 --checkpoint model_52500.pt \
    --reset_noise_std 0.05
```

logs を消した場合は、本ディレクトリの `model_52500.pt` を
`scripts/rsl_rl/logs/rsl_rl/k1_flat/<任意のrun名>/` に置けば同様に resume できる。

**注意 (この系譜共通):**

* resume には `--reset_noise_std 0.05` が必須 (action noise std が収束済みで、
  optimizer state ごと載せると std が負に落ちてクラッシュする)。
* `--max_iterations N` は「追加 N イテレーション」の意味。
* 派生タスクの環境は `K1FlatStancePlaneCfg` 系から派生させること。
  素の `K1FlatEnvCfg` 系 (凹凸 0.7 地形・摩擦 0.3〜・stance_ratio 0.5・no_fly なし・±1.5)
  に載せると学習分布が食い違い、本ポリシーの特性 (接地重視・平面高速) を壊す。

## 学習時の環境設定 (要点、詳細は同梱 `env.yaml`)

| 項目 | 値 |
|---|---|
| 地形 | 平面 0.7 / ランダム凹凸 0.3 (noise 0.01-0.04) |
| 摩擦 DR (static/dynamic) | U(0.6, 1.0) |
| stance_ratio (feet_phase) | 0.60 |
| no_fly (両足空中ペナルティ) | weight 4.0 |
| 速度レンジ | x ±2.0 / y ±0.9 / yaw ±1.0 (固定、extreme prob 0.35) |
| 高速域ゲート緩和 (1.5→1.8 m/s) | base_height 床 0.53→0.48、feet_parallel 0.5 倍 |
| 仕上げ報酬 | joint_power_l2 -1.5e-5、flat_orientation_l2 -30 |
| 関節初期角 | オフセット加算 ±30° (reset_joints_by_offset、リミット clamp) |

## 既知の性質

* 速度上限は「フライト禁止 + 最大 2.0 Hz」の物理制約でほぼ天井 (2.0 指令 → 1.88)。
  これ以上はケイデンス増かフライト許可が必要。
* 2.0 m/s 指令時は接地中の足速度 ~0.5 m/s の滑り成分を含む (摩擦 0.6+ で学習済みだが
  実機の床材次第では要確認)。
* 仕上げ学習をさらに回すとパワーは減るが 2.0 m/s 追従が壊れる
  (省エネ仕上げは iter ~53500 で実速度 1.69 まで劣化を確認済み)。
* 揺れ罰 (ang_vel_xy 増量等) も ±2.0 の高速歩容と強競合し、+300it で 2.0 m/s 追従が
  崩れ始める (+500it で 1.21)。本 checkpoint (+200it) が膝。さらに揺れを削る場合は
  速度ゲート付き揺れ罰を検討のこと。
* 速度コマンドの学習分布は y ±0.9。**y 1.2 m/s は分布外** (ゲート学習側は y ±1.2 を
  使うため、横の追従が課題になったら y 範囲拡張の finetune が必要)。
