# コースを作り直す学習 (replan run) の引き継ぎ

最終更新: 2026-12-06 / ブランチ `feat/dribble_target_rebuild` / コード commit `de32a2d`

この文書は、次に作業する人 (AI を含む) が、これだけを読んで学習を再開し、評価し、判断の経緯を追えるように書いている。
環境全体の説明は [../README.md](../README.md) (2026-10-22 時点) を先に読むこと。

---

## 1. いまの状態 (2026-12-06)

- **学習は止めてある**。PC の再起動のため、ユーザーの指示で 2026-12-06 04:10 UTC ごろ止めた。
  - 止めたラン `logs/rsl_rl/k1_dribble_target/2026-12-06_03-52-35` は 20,083 回目まで (model_20000 のみ)。**使わない**。再起動後は最初からやり直す。
  - `logs/rsl_rl/k1_dribble_target/2026-12-06_03-25-41_smoke_replan` は 60 回の動作確認。これも使わない。
- **次にやること**: [run_replan.sh](run_replan.sh) で 19999 から 40,000 回の学習を始める (約 4〜5 日、1 回 約 9〜10 秒)。
- 基準の評価 (59997 を作り直す形で評価) は済んでいる (4 章)。学習の途中・終了後に同じ評価をして比べる。

## 2. この学習で何を改善するのか

これまでのドリブルは、ボールがコースから外れると「戻る動作」(recovery) に入り、5 秒で戻れなければコース外れで打ち切っていた。
L10 の評価では、失敗の大半がこのコース外れだった (model_59997: 5 秒の判定でコース外れ 0.38)。

一方、推論側 (実機・MuJoCo・3v3 の試合シミュレーション) では、ボールがコースから外れたら**ボールの位置からコースを引き直す**
(replan) ほうが自然で、MuJoCo で 59997 を使って 30/30 成功、ボールとの距離の 95% 点 0.47 m だった。
学習でも同じ形にして、「外れたら戻る」ではなく「外れても今のボールの位置から続ける」ドリブルを学ばせるのが目的。

まとめて 1 回で入れる変更 (ユーザーが 2026-12-02 に「1 回に 1 つだけ変える」ルールの例外として決定):

1. **作り直し (replan)**
   - ボールとコースの距離が 0.2 m 以上になったら、ボールの位置から新しいコースを作る。作り直したあと 0.5 秒は作り直さない。
   - 新しいコース = ボール → つなぐ点 までの直線 + 元のコースのつなぐ点から先。0.1 m 間隔。
     - 折れ線のコース: つなぐ点 = 今の位置より先の最初の頂点 (なければ終点)。
     - 曲線のコース: つなぐ点 = 元のコースで今の位置から 1.0 m 先。
   - 参照速度は作り直す直前の参照速度から続ける (`path_speed_profile(v_start=...)`)。0 からやり直さない。
   - 作り直したステップでは、進んだ量の報酬 (potential の差) を 0 にする (`rewards._potential_progress`)。
   - **戻る動作とコース外れの打ち切りはなくす**。ボールが 4 m 離れたときの打ち切り (`ball_too_far`) と、元の制限時間は残す (作り直しても延ばさない)。
2. **コースの形**
   - 半分を、経路計画 (pathplan_lib) に近い折れ線にする: 1 区間 2〜6 m、障害物 (半径 0.8 m) を避ける頂点 0〜2 個、区間のつなぎで最大 ±90° 曲がる。
     長さは、参照速度で走った時間がレベルのプールのコースと同じくらいになるように決める。
   - 残り半分は今までの L1〜L10 の曲線。
   - 停止点をなくす (実機のコースには停止点がないため)。

報酬の向きを目標の点へ変える変更 (`ball_vel_dir_to_carrot`) は**入れない** (5 章で不採用になったため)。

## 3. 再開のしかた

前提: Python は `/workspace/isaaclab/_isaac_sim/python.sh` (IsaacLab 2.3.2 の kit)。`python3` は無い。rsl-rl-lib は **3.0.1** が必要。
GPU は RTX 4070 SUPER 12GB で、2048 環境・ミニバッチ 16 が上限。**Isaac は同時に 1 つだけ**動かすこと。

```bash
cd /workspace/isaaclab/IsaacLab-K1-Locomotion
nohup docs/dribble_target/replan_run/run_replan.sh > /path/to/train_replan.log 2>&1 &
```

確認すること (動作確認では全部 OK だった):

- ログに `[override] applied 10 env + 0 agent overrides`。上書きの中身は [overrides/override_replan.json](overrides/override_replan.json)。
- `Metrics/dribble_target/replan_count` が 0 より大きく、`Metrics/dribble_target/planner_path` が 0.5 前後。
- 始めは L1 から。Stage2 の始めは転倒がとても多い (base_height 0.24 など) のは正常。回復は**累積サンプル数** (iteration × 2048 × 48) で判断し、約 1,600 回が目安。

止めるとき: `pkill -f` は使わず、PID を指定して止める。`python.sh` は子プロセス `kit/python/bin/python3` を作るので、それも止める (必要なら `kill -9`)。

## 4. 評価

### 4.1 作り直す形の評価 (この学習の主な評価)

```bash
docs/dribble_target/replan_run/run_eval_replan.sh logs/rsl_rl/k1_dribble_target/<run>/model_XXXXX.pt <名前>
/workspace/isaaclab/_isaac_sim/python.sh docs/dribble_target/replan_run/tools/summarize_replan_eval.py docs/dribble_target/replan_run/results/<名前>_curve.json docs/dribble_target/replan_run/results/<名前>_poly.json
```

- 条件: 立った状態から開始・停止点なし・512 環境・9000 ステップ・L10 に固定。曲線だけ (`--planner_prob 0`) と折れ線だけ (`--planner_prob 1`) の 2 本。1 本 約 9 分。
- エピソードは最後まで走らせる (30〜50 秒)。最初のエピソード (env.reset 直後) は数えない。
- Isaac のスクリプトは終了 (app.close) で止まったままになることがある。JSON ができていれば、PID を指定して止めてよい。
- 推論側に報告する項目: 成功・転倒・時間切れ、作り直しの回数 (平均・95% 点)、ボールとの距離 (中央値・95% 点)、強く蹴った割合 (ボールの速さ > 参照速度 + 0.3 m/s の時間の割合)。

基準 (model_59997 = `logs/rsl_rl/k1_dribble_target/2026-11-14_23-58-20/model_59997.pt`、[results/cmpR.json](results/cmpR.json)):

| コース | エピソード | 成功 | 転倒 | 時間切れ | 作り直し 平均 / 95% 点 | 距離 中央値 / 95% 点 | 強く蹴った割合 |
|---|---|---|---|---|---|---|---|
| L10 の曲線だけ | 999 | 0.751 | 0.060 | 0.189 | 7.1 / 22 | 0.235 / 0.455 m | 6.8% |
| 折れ線だけ | 1911 | 0.960 | 0.020 | 0.019 | 4.3 / 15 | 0.235 / 0.465 m | 7.5% |

- 曲線の時間切れは、作り直しが多い回に集中している (時間切れの回は中央値 17 回、成功した回は 3 回)。
  制限時間はコースを作ったときに決まり (参照速度どおりの時間 × 1.3 + 5 秒、上限 90 秒)、作り直しでは延びない。
  **学習しても時間切れが減らなければ、作り直したときに制限時間を延ばすかをユーザーに相談する** (勝手に変えない)。
- ここの転倒は 30〜50 秒のエピソード全体での割合なので、5 秒 / 8 秒で打ち切る評価の値とは比べられない。

### 4.2 以前の形の評価 (戻る動作あり、5 秒 / 8 秒)

`tools/diag_offpath.py --recover train --start stand --no_stops --num_envs 512 --steps 9000 --timeout_s 5` (8 秒は `--timeout_s 8`)。
59997 は 5 秒で成功 0.578・転倒 0.021・コース外れ 0.380、8 秒で成功 0.687・転倒 0.035。
作り直す学習のモデルは戻る動作を学んでいないので、この評価はそのままでは比べられない。

### 4.3 採用の判定のしかた (推論側と決めたもの)

1 点の checkpoint はばらつく (59997 の前後で 5 秒の転倒が 0.021〜0.035)。比べるときは**前後 6 点** (例: 56000, 57000, 58000, 59000, 59500 と最後) を評価し、中央値で比べる:

- 転倒の中央値 ≤ 基準の中央値 + 標準誤差 (std/√6)
- 成功の中央値 ≥ 基準の中央値
- 両方満たしたら、その中で一番転倒が少ない checkpoint を採用する。

## 5. これまでの学習と判断 (新しい順)

| 日付 | ラン | 内容 | 結果 |
|---|---|---|---|
| 12-06 | 2026-12-06_03-52-35 | この学習 (作り直し + 折れ線) | 再起動のため 20,083 回で停止。やり直す |
| 12-01〜12-06 | 2026-12-01_18-13-45 | 19999 から、報酬の向きをボール → 目標の点 (0.7 m 先) に (`override_carrot.json`、commit c2ac697) | **不採用**。6 点の中央値で 5 秒の転倒 0.032 > 基準 0.026。8 秒の成功 0.713 ≥ 0.689 は満たした。強く蹴った割合は 5.5% → 4.2% と良くなった ([results/cmpCN.json](results/cmpCN.json)) |
| 11-30〜12-01 | 2026-11-30_14-31-05 | 19999 から、59997 と同じ設定の基準ラン (`override_nospeed.json`) | 横ばいになったので 31,500 回で停止 |
| 11-28 | 2026-11-28_13-29-09 | 59997 から、速さのカリキュラム (0.8 → 1.5 m/s) | 不採用 (転倒 0.033) |
| 11-20 | 2026-11-20_09-24-18 | 59997 から、コースの外へ蹴る動きへの罰と内へ戻す報酬 (B) | 不採用 (転倒 0.035) |
| 11-17 | 2026-11-17_17-13-18 | 59997 から、外向きのボールの速さへの罰 (A) | 不採用 (転倒 0.049) |

- 2026-11-30 にユーザーが、59997 の上に積み重ねるのをやめ、歩行だけのモデル
  `logs/rsl_rl/k1_dribble_target_walk_phase/refspeed_init/model_19999.pt` から毎回学習することに決めた (比較を公平にするため)。
- いま一番良いモデルは model_59997 のまま。推論側は 59997 を使っている。

## 6. 作業のルール (ユーザーと決めたもの)

- 決めたことは、相談せずに変えない。分からないことは推測せず聞く。
- 1 回の学習で変えるのは 1 つだけ (この学習の 2 つをまとめるのは例外として決定済み)。
- Isaac (学習・評価) は同時に 1 つだけ。
- 評価スクリプトは `torch.no_grad` を使う。env.reset 直後の最初のエピソードは数えない。
- TensorBoard は `EventAccumulator(path, size_guidance={'scalars': 0})` で全部読む。
- `git add -A` はしない。ファイルを指定して add する。次は add しない:
  ルート直下の `k1_dribble_target_env_cfg.py`、削除された `logs/.../model_*.pt`、`docs/dribble_target/walk_policy/`、`scripts/rsl_rl/gating_walk_policy.py`。
- push はユーザーがする。
- ユーザーへの返事は日本語。推論側の AI に渡す文章は、最初の行に「Written for:」を書く。

## 7. 未決のこと

- 推論側への質問: 作り直しの判定に使うボールの位置は、フィルタした値か生の値か (学習では真の位置を使っている)。
- ユーザーへの質問 (推論側から): 戦略側で「ボールを持っている」判定に「自分より近い相手がいない」を足してよいか。
  3v3 のシミュレーションで、ドリブル中の転倒 5 回はすべて相手が 0.25 m 以内にいた。
- 私が決めた細部で、まだ確認されていないもの: 折れ線の長さを時間で合わせること、1 区間 2〜6 m、区間のつなぎ ±90°。
- 分かっている制限:
  - 折れ線の制限時間は、プールのコースの 0.52〜1.38 倍になる (上限 90 秒に当たることがある)。
  - 曲線のコースで作り直すと、つなぎ目で参照速度が約 0.29 m/s まで下がる区間が約 1 m ある。
  - `robot_path_progress` は点の間隔が一定 (0.1 m) と仮定しているが、作り直した直線部分は 0.1 m 以下になる。
- あとでやる案 (ユーザー、12-03): 遅いドリブル = ボールのキープ・背中からのプレスに耐える、速いドリブル = 運ぶ。
  停止を長くする・後ろから押し続ける・相手の向きを入力するなどを、1 回に 1 つずつ別の学習で。順番は相談して決める。

## 8. ファイル

| ファイル | 内容 |
|---|---|
| [run_replan.sh](run_replan.sh) | この学習の起動 |
| [run_eval_replan.sh](run_eval_replan.sh) | 作り直す形の評価 (曲線だけ・折れ線だけ) |
| [overrides/override_replan.json](overrides/override_replan.json) | この学習の設定の上書き (`scripts/rsl_rl/config_overrides.py`、null は None) |
| [overrides/override_nospeed.json](overrides/override_nospeed.json) / [override_carrot.json](overrides/override_carrot.json) | 基準ラン / 報酬の向きのランの上書き (参考) |
| [tools/diag_offpath.py](tools/diag_offpath.py) | 評価スクリプト (`--replan --planner_prob`、`--timeout_s`、`--speed_stage`) |
| [tools/summarize_replan_eval.py](tools/summarize_replan_eval.py) | 作り直す形の評価のまとめ |
| [tools/unit_replan.py](tools/unit_replan.py) | 作り直しと折れ線の関数の CPU テスト |
| [results/](results/) | 59997 の作り直す形の評価 (`diagR59997_*.json`、`cmpR.json`)、報酬の向きのランの判定 (`cmpCN.json`) |

コードの本体は `source/.../dribble_target/mdp/commands.py` (`replan_dist_m`, `replan_lockout_s`, `replan_curve_anchor_m`,
`planner_polyline_prob`, `planner_*`, `generator_no_stops`、関数 `planner_legs` / `truncate_legs` / `vertex_indices_mask`、
メソッド `_planner_paths` / `_replan_from_ball`) と `mdp/rewards.py` (`_potential_progress`)。新しい設定は全部、既定では無効。

進捗のページ (ユーザー用): https://claude.ai/artifact/QXEifPDUQ6esc2FvxrWqkz
