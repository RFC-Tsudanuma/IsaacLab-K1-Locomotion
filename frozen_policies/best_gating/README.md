# best_gating — 歩行 ⇄ その場回転 ゲーティング融合モデル

`Isaac-Velocity-Flat-Gating` (`K1FlatGatingCfg` + `GatingPPO`) の凍結成果物。
凍結 expert 2 本 (現行は `best_walk/model_69437.pt`, `best_turn/model_10500.pt`) とゲート MLP を
1 つの ONNX に融合してある (`scripts/rsl_rl/export_gating_policy.py`)。

## 現行 (2026-12-09 採用、実機未検証)

歩行 expert が人工芝世代 `best_walk/model_69437.pt` (地形 turf・位相周波数の前進加算
`forward_gain 0.5` の max 合成・摩擦上限 2.0・パワー仕上げ) に差し替わったのに合わせ、
**回転 expert (pivot) とゲートの両方を再学習**した。学習環境の摩擦 DR も歩行と同じ
U(0.3, 2.0) per_env に揃えてある (`K1FlatGatingCfg.__post_init__`)。位相周波数の前進加算と
歩行側の報酬変更は `K1FlatTransitionCfg` が `walk_ref = K1FlatStancePlaneWideCfg()` から
取り込むので自動追従する (手当てが要ったのは摩擦の上限値だけ)。

| | |
|---|---|
| 融合 ONNX | `gating_2500_walk69437_turn10500.onnx` |
| ゲート重み | `model_2500.pt` (`2026-12-08_20-33-36_gate_v9_walk69437_turn10500`、スクラッチ 2 GPU × 2048 env、3000 it 回して **it2500 を採用**) |
| 凍結 expert | `best_walk/model_69437.pt` + `best_turn/model_10500.pt` (**両方新しい**) |
| 検証 | torch 等価性 `max|Δaction| = 1.57e-05` (64 乱数入力) / mode=0 vs `best_walk/policy.onnx` `≤ 1.20e-04`・mode=1 vs `best_turn/policy.onnx` `≤ 1.60e-04` (実ロールアウトで w が自モードに飽和したサンプル、`scripts/rsl_rl/check_gating_onnx.py`) |
| 旧ゲート | `old/model_2999_walk64440_turn10000.pt` + `old/gating_2999_walk64440_turn10000.onnx` |
| 学習ログ | `scripts/rsl_rl/gate_v9_nohup.log` / pivot 側は `turnfast_v3_nohup.log` |

学習終了時 (it2999): `Gate/turn_weight_in_turn` 0.787、`in_walk` 0.040、`mismatch_frac` 3e-4、
`transition_s` 0.109、`turn_success_rate` 0.924、転倒終了 16.1 %。

### 採用 checkpoint を 2999 にしない理由

末期 (2800 → 2999) で回転中の歩行混合が増え、pivot が一段遅くなった個体に落ちている。
凍結 expert を新しい方 (walk 69437 + turn 10500) で固定し、ゲートだけ入れ替えた比較
(`eval_pivot_overhead.py`、1024 env・中央値・exit 5°・seed 0、合計時間 / turn 中の転倒率):

| 条件 | 旧ゲート v8 据え置き | v9 it2000 | **v9 it2500 (採用)** | v9 it2999 |
|---|---|---|---|---|
| 停止 180° | 1.14 s / 0.59 % | 1.10 s / 0.59 % | 1.12 s / 0.88 % | 1.18 s / 0.49 % |
| 前進 1.0 180° | 1.06 s / 0.49 % | 1.06 s / 0.20 % | 1.10 s / 0.29 % | 1.24 s / 0.49 % |
| 前進 2.0 180° | 1.04 s / 0.29 % | 1.08 s / 0.49 % | 1.04 s / 0.49 % | 1.28 s / 0.59 % |
| 前進 2.0 120° | 0.68 s / 0.39 % | 0.76 s / 0.29 % | **0.66 s** / 0.49 % | 0.82 s / 0.59 % |
| 横 1.9 180° | 1.34 s / 0.10 % | 1.12 s / 0.59 % | **1.16 s** / 0.29 % | 1.50 s / 0.29 % |
| 横 1.9 120° | 0.88 s / 0.20 % | 0.86 s / 0.10 % | 0.88 s / 0.10 % | 1.14 s / 0.10 % |

it2999 は全条件で旧ゲートより 0.04〜0.26 s 遅い。it2500 は旧ゲート比で 4 条件改善 /
2 条件同等 / 1 条件 +0.04 s、特に横 1.9 からの 180° が -0.18 s。転倒差は全て 1〜9/1024 の
ノイズ帯。it2000 も同等だが横 180° の転倒だけ 0.59 % と他候補の 2 倍なので 2500 を採った。
**旧ゲート据え置きでも性能はほぼ同じ**だが、v8 は walk 64440 + turn 10000 を凍結して
学習しており現行 expert と分布が違うため、同分布で学習した v9 を採る。

**C++ 側の注意 (この世代で変わった点)**: 歩容位相の周波数に**前進加算**が入り、横加算との
合成が max になった。
`freq = base(||cmd||) + max(0.5 · max(|vx| - 1.5, 0), 0.75 · max(|vy| - 0.5, 0))`
(`best_walk/README.md` 参照)。booster_k1_locomotion 側は 04f88c2 で対応済みで、
デプロイは `phase_freq_forward_gain:=0.5` / `phase_freq_lateral_gain:=0.75` /
`phase_freq_low_hz:=1.8` で起動すること。turn 中は cmd = 0 なので 1.8 Hz のまま。

**計測時の落とし穴**: `eval_pivot_overhead.py` の `runner.load()` に `map_location` が
無く、`--device cuda:1` だとゲートの重みが無言で読まれず**未学習ゲート
(w = sigmoid(±4) = 0.982 固定) を測ってしまう** (2026-12-09 に踏んで修正済み)。
`turn 中の w` がどの条件でも 0.982 ぴったりならこれ。

## 旧現行 (2026-11-21 採用、実機未検証)

歩行 expert が摩擦 DR 拡張版 R9 (`best_walk/model_64440.pt`、摩擦 U(0.3, 3.0) per_env +
遊脚クリアランス罰) に差し替わったのに合わせ、**回転 expert とゲートの両方を再学習**した。
ゲート・回転側の学習環境も摩擦 DR を歩行と同じ U(0.3, 3.0) per_env に揃えてある
(`K1FlatGatingCfg.__post_init__`、commit 896cec3)。

| | |
|---|---|
| 融合 ONNX | `gating_2999_walk64440_turn10000.onnx` |
| ゲート重み | `model_2999.pt` (`2026-11-20_17-34-09_gate_v8_walk64440_turn10000`、スクラッチ 2 GPU × 2048 env、3000 it) |
| 凍結 expert | `best_walk/model_64440.pt` + `best_turn/model_10000.pt` (**両方新しい**) |
| 検証 | torch 等価性 `max|Δaction| = 8.1e-6` (64 乱数入力) / mode=0 vs `best_walk/policy.onnx` `≤ 4.4e-5` / mode=1 vs `best_turn/policy.onnx` `≤ 9.2e-5` (歩行位相履歴) ・`≤ 1.2e-2` (静止プライム履歴、w = 0.97 で歩行が 3 % 残るぶん) |
| 旧ゲート | `old/model_2999_walk56444_turn9000.pt` + `old/gating_2999_walk56444_turn9000.onnx` |
| 学習ログ | `scripts/rsl_rl/gate_v8_nohup.log` / pivot 側は `turnfast_v2_nohup.log` |

学習終了時: `Gate/turn_weight_in_turn` 0.758、`in_walk` 0.038、`mismatch_frac` 2e-4、
`transition_s` 0.133、転倒終了 9.4 %。

### 計測 (`eval_pivot_overhead.py`、1024 env・中央値・exit 5°、転倒は turn 中)

いずれも凍結 expert は新しい方 (walk 64440 + turn 10000) で固定し、ゲートだけ入れ替えた比較。

| 条件 | 旧ゲート据え置き | 新ゲート 2999 |
|---|---|---|
| 停止 180° | 1.08 s / 0.20 % | 1.08 s / 0.20 % |
| 前進 1.0 180° | 1.18 s / 0.00 % | 1.16 s / 0.39 % |
| 前進 2.0 180° | 1.38 s / 0.20 % | **1.12 s** / 0.68 % |
| 前進 2.0 120° | 1.14 s / 0.20 % | **0.66 s** / 0.10 % |
| 横 1.9 180° | 1.10 s / 0.59 % | **1.08 s / 0.39 %** |
| 横 1.9 120° | 0.90 s / 0.39 % | **0.86 s / 0.20 %** |

転倒差の確認 (4096 env・seed 1):

| 条件 | 旧ゲート | 新ゲート |
|---|---|---|
| 前進 1.0 180° | 1.18 s / 0.05 % (2/4096) | 1.14 s / 0.39 % (16/4096) |
| 前進 2.0 180° | 1.38 s / 0.10 % (4/4096) | **1.10 s** / 0.54 % (22/4096) |
| 前進 2.0 120° | 1.14 s / 0.15 % (6/4096) | **0.66 s** / 0.10 % (4/4096) |

**採用理由と唯一の退行**: 新ゲートは「速度を落とさずに回る」方策を獲得しており、
高速進入の回転時間が 1.02 → 0.74 s、2.0 m/s からの 120° は合計 1.14 → 0.66 s
(再加速 0.00 s = 歩行に戻す時点で既に 0.5 m/s 以上を保っている) と無進捗時間が大きく減る。
回転中の惰走距離も増えていない (2.0 m/s 180° で 0.88 → 0.84 m、停止スタートは 0.11 m で同等)
ので「走りながら曲がる別物」ではなく、純粋に速い pivot。
横進入・120°・停止スタートでは転倒も改善。

**ただし前進しながらの 180° 全反転だけは転倒が 0.05→0.39 % / 0.10→0.54 % と実際に増える**
(4096 env で有意。途中 checkpoint model_2000/2500 でも 0.2〜0.7 % で張り付いており、
速さと転倒はこの方策の性格としてセット。中間点で両取りはできない)。
絶対値が 0.5 % 前後で受入れ基準内、かつ利得が広いため採用したが、
**停止せずに 180° 反転する用途で 0.5 % が許容できないなら、先に減速してから pivot すること**
(停止スタートなら 0.20 %)。

## 旧々現行 (2026-11-16 採用)

歩行 expert を横移動拡張版 (`best_walk/model_56444.pt`、y ±1.9 m/s) に差し替えたのに合わせ、ゲートをスクラッチで再学習した。

| | |
|---|---|
| 融合 ONNX | `gating_2999_walk56444_turn9000.onnx` |
| ゲート重み | `model_2999.pt` (`2026-11-16_04-54-41_gate_v7_walk56444`、2 GPU × 2048 env、3000 it、歩行コマンド y ±1.9) |
| 凍結 expert | `best_walk/model_56444.pt` + `best_turn/model_9000.pt` (回転 expert は据え置き) |
| 検証 | torch 等価性 `max|Δaction| = 3.8e-6` (64 乱数入力) / mode=0 vs `best_walk/policy.onnx` 差 0 (小振幅乱数入力、w=0)。mode=1 の expert 単体パリティは乱数入力では w が 1 に寄らず未実施 |
| 旧ゲート | `old/model_5897.pt` (番号最大の自動解決で拾われないよう退避)、`gating_5897_turn9000.onnx` は旧歩行 52700 焼き込みのまま |

**C++ 側の注意**: 歩容位相の周波数に横加算が増えた。
`freq = 1.8 + max(||cmd_xy|| - 1.0, 0) * 0.25 + max(|vy| - 0.5, 0) * 0.75` (`best_walk/README.md` 参照)。
`cmd_phase_freq` を合わせないと横移動で位相がずれる。

pivot 計測 (`eval_pivot_overhead.py`、新歩行 56444 + 回転 9000、合計時間の中央値 / turn 中の転倒率):

| 条件 | 旧ゲート 5897 | 新ゲート 2999 |
|---|---|---|
| 進入 0 m/s、180° (1024 env) | 1.16 s / 0 % | 1.12 s / 0 % |
| 進入 1.0 m/s、120° (1024 env) | 0.92 s / 0.1 % | 0.98 s / 0 % |
| 進入 1.5 m/s、120° (1024 env) | 1.00 s / 0.1 % | 1.04 s / 0 % |
| 進入 2.0 m/s、120° (4096 env) | 1.16 s / 0.73 % | 1.20 s / 0.34 % |

新ゲートは高速進入の転倒が半分、所要時間は進入ありで 0.04〜0.06 s 長い。途中の model_2000 は時間が旧と同等 (2.0 m/s で 1.14 s) だが転倒 0.61 % で旧と差が無い。
横移動からの進入 (`--entry-vy`、120°、2048 env、旧 / 新): 横 1.0 m/s で 1.04 s / 0.15 % → 1.06 s / 0.05 %、
横 1.9 m/s で 0.86 s / 2.93 % → 0.96 s / 2.05 %。横 1.9 からの進入は新旧とも 2 % 台で転ぶ (回転 expert は横進入を学習していない)。

## 旧々々現行 (2026-11-06 採用)

| | |
|---|---|
| 融合 ONNX | `gating_5897_turn9000.onnx` |
| ゲート重み | `model_5897.pt` (`2026-10-31_..._gate_v4` 由来。2026-11-05/06 の追加学習 v5/v6 は高速進入で退行したため**不採用**) |
| 凍結 expert | `best_walk/model_52700.pt` + `best_turn/model_9000.pt` (**回転 expert を歩行中進入向けに再学習**) |
| 検証 | torch 等価性 `max|Δaction| < 1e-4` / mode=0 vs `best_walk/policy.onnx` `≤ 2.2e-3` / mode=1 vs `best_turn/policy.onnx` `≤ 3.8e-4` |
| 計測・判断の詳細 | [`PIVOT_FIXED_COST_MEMO.md`](PIVOT_FIXED_COST_MEMO.md) |

1.0 m/s で歩きながら pivot に入って転倒 0.20 % (1024 env)。旧 expert は 12.9 % (ゲート経由) /
29.7 % (expert 単体) で落ちていた。停止 → 180° pivot → 1.0 m/s 復帰は合計 1.12 s・転倒 0 %。

以下の「来歴」以降は gate_v1 (model_2500) 当時の記述。インタフェース・学習時の要点は現行でも有効。

## 来歴

| | |
|---|---|
| 学習 run | `scripts/rsl_rl/logs/rsl_rl/k1_gating/2026-09-23_01-11-33_gate_v1` (2 GPU × 2048 env, 3000 it) |
| checkpoint | `model_2500.pt` (平均報酬 72.0・転倒終了 0.089・turn 成功率 0.853 で系列ベスト。2999 は 63.8 / 0.090 / 0.785) |
| エクスポート | `gating_2500.onnx` (torch との等価性: 64 乱数入力で max |Δaction| = 3.3e-5) |
| 学習ログ | `scripts/rsl_rl/gating_v1_nohup.log` |

## インタフェース (C++: booster_k1_locomotion rl_policy_isaaclab_node, branch feat/gating_walk_turn)

```
入力  command      [1, 3]        現モードの意味: walk (vx, vy, ωz) / turn (0, 0, Δψ/π)
      obs_history  [1, 100, 49]  歩行ポリシーと同一レイアウト。コマンド枠 [6:9] は現モードの値
      mode         [1, 1]        0.0 = walk, 1.0 = turn
出力  actions      [1, 12]       混合後の生アクション (スケール 0.5 は C++ 側)
      turn_weight  [1, 1]        ゲート重み w (回転側)。ログ用
```

契約:
* **モード切替の瞬間に obs_history 全フレームのコマンド枠 [6:9] を 0 にする**
  (学習環境 `TransitionCommand.zero_command_history_on_switch`)。履歴のタイル埋めはしない。
* 非アクティブ expert へのコマンド枠マスクはモデル内部で行う (C++ は 1 本の履歴を持てばよい)。
* 歩容位相は歩行と同じマッピング (1.8 Hz @ ≤1.0 m/s → 2.0 Hz @ 1.8 m/s)。turn 中は cmd_xy=0 なので 1.8 Hz。
  C++ は `phase_freq_low_hz:=1.8` で起動すること (既定 1.5 は 2026-07 世代用)。
  2026-12-09 世代からは前進・横の加算 (max 合成) も必要:
  `phase_freq_forward_gain:=0.5` / `phase_freq_lateral_gain:=0.75` (上の「C++ 側の注意」参照)。
* 位相ゼロ化: 学習は ||cmd|| < 0.05 (turn では |Δψ| < 9°)、C++ は 0.1 + 1 周期の graceful stop (従来どおり)。

## 学習時の要点

* 両 expert 凍結。ゲート = 小 MLP (入力: モード one-hot / コマンド / 直近 4 フレーム /
  両 expert の提案アクション) → logit、`w = sigmoid(logit + ±4 のハード切替事前分布)`。
* 内発報酬: 平滑化 -5(Δw)^2、モード整合 -2|w - target| (切替後 0.5 s 猶予)。転倒罰 -400。
* 学習終了時 `Gate/turn_weight_in_turn` ≈ 0.74-0.76、`in_walk` ≈ 0.02-0.04。
  **この 0.74 は「turn 中も 1/4 歩行 expert を混ぜている」という意味ではない。**
  猶予 15 step 後には w が 0/1 に飽和しており (`consistency_penalty` ≈ 1e-4)、
  0.74 は遷移中のランプに引っ張られた平均値 (`PIVOT_FIXED_COST_MEMO.md` §6 参照)。
