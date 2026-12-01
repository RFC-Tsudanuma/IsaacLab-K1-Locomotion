# IsaacLab-K1-Dribbling

K1の歩行の訓練をIsaacLabで行うためのリポジトリ  
[https://github.com/HarukiOgawa1/IsaacLab-K1-Dribbling](https://github.com/HarukiOgawa1/IsaacLab-K1-Dribbling)をコピーして歩行に関する機能のみにした

## Win-the-ball キック学習

`Isaac-Velocity-Flat-K1-Win-The-Ball-Kick-v0` は前方の静止球から学習する。
前方（開始姿勢の正面 ±45°）の目標球速は 0.8〜2.0 m/s のまま高速度側を
多くサンプルし、方向・速度が一致した場合の速度報酬を目標速度に応じて最大2倍にする。
側方の指令分布と後方の目標球速 0.25〜0.8 m/s は変更しない。

方向カリキュラムが後方まで解禁された後、後方指令の直近1000エピソードで、
キック成立かつ方向誤差15°以内の割合が80%以上を500 iteration維持すると、
初速0.2 m/sでロボットに向かって転がる球を導入する。維持判定は窓の揺らぎで
途切れないよう、80%未満が10 iterationを超えて続いた場合だけ数え直す。以降は転がる球の同じ
速度段階だけで同じ成功条件を評価し、0.4、0.6、0.8、1.0 m/sへ進む。
各段階のエピソードは静止球と転がる球をそれぞれ50%の確率で生成する。
配置は従来どおり前方0.4〜1.0 m、左右±0.5 m。

転がる球の成立判定には足とボールの接触と球速ベクトルの変化を要する。
`Curriculum/moving_ball/` の stage、success_rate、held_iterations で進捗を確認する。
カリキュラムの履歴・段階はチェックポイントに保存されず、再起動時は静止球から
評価し直す。再開時は `train.py --moving_ball_stage N`（0〜5、球速 0.2×N m/s）で
開始段階を指定できる（方向カリキュラムの `--curriculum_stage` とは別）。PLAY設定は学習と同じく前方矩形から50%の確率で0.4 m/sの球を
ロボットへ転がす（カリキュラムは無効で固定値）。`play.py` の `--ball_speed`
（0で静止球のみ）と `--moving_ball_prob` で速度と割合を変更できる。

学習の数値発散を防ぐため、`clip_actions = 10.0`（scale 0.5 で関節目標 ±5 rad 相当）とし、
`ball_vel` 観測（policy / critic）を ±10 m/s でクリップする。どちらも正常な値には効かない。
policy 観測ノイズ（`ball_vel` ±0.4 m/s など）は walk_kick と同じで、学習時は有効、PLAY では無効。
