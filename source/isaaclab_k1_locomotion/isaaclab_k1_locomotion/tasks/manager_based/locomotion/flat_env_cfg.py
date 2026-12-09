# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.assets import ArticulationCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg

from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from .rough_env_cfg import K1RoughEnvCfg, K1PolicyCfg, K1CriticCfg, _COMMAND_THRESHOLD
from .velocity_env_cfg import CurriculumCfg
from .history_layout import HISTORY_LENGTH
from .mdp.obs_noise_models import SensorArtifactNoiseCfg
import copy
import math
import os

# make_k1_usd_torsional.py が生成する、足裏にトーショナル摩擦 (スピン抵抗) を
# 書き込んだ K1 の USD。URDF を変更したらスクリプトを再実行して作り直すこと。
_K1_TORSIONAL_USD_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "../../../../../../assets_soccer/booster_robotics_robots/K1/usd_torsional/K1_locomotion.usd",
)
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from .mdp.events import randomize_floor_friction, randomize_phase_freq_offset, randomize_rigid_body_inertia
from .mdp.commands import (
    MODE_TURN,
    MODE_WALK,
    ExtremeVelocityCommandCfg,
    LateralVelocityCommandCfg,
    TargetHeadingCommandCfg,
    TransitionCommandCfg,
)
from .mdp.observations import transition_mode
from .mdp.rewards import (
    feet_landing_impact,
    feet_landing_vel,
    feet_heel_strike,
    com_jerk_l2,
    base_ang_acc_l2,
    joint_power_l2,
    feet_stride_length,
    feet_slide_deadband,
    feet_swing_clearance,
    both_feet_not_in_contact,
    track_heading_exp,
    heading_progress,
    feet_air_time_heading,
    settle_stillness,
    settle_ang_stillness,
    settle_ang_vel_l1,
    foot_spin_in_contact,
    base_xy_drift_l2,
    base_lin_vel_xy_l2,
    mode_gated,
)
from .mdp.curriculums import (
    modify_command_resampling_time_range,
    lin_vel_command_curriculum,
    modify_push_robot,
    extreme_command_curriculum,
    turn_angle_curriculum,
    reset_base_velocity_curriculum,
)


# 段差・坂道なし、ランダムノイズのみの軽く凹凸した地面
NOISY_FLAT_TERRAIN_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=5.0,
    num_rows=5,
    num_cols=5,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,
    curriculum=False,
    sub_terrains={
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.7,
            noise_range=(0.01, 0.04),
            noise_step=0.01,
            border_width=0.25,
        ),
        "plane": terrain_gen.MeshPlaneTerrainCfg(proportion=0.3),
    },
)


# 平面重視版 (2026-09-09): 実機デプロイは完全平面のみという運用実態に合わせ、
# 平面 0.7 / 凹凸 0.3 に反転した地形。凹凸を少し残すのはロバスト性と足上げ高さの保険。
PLANE_HEAVY_TERRAIN_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=5.0,
    num_rows=5,
    num_cols=5,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,
    curriculum=False,
    sub_terrains={
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.3,
            noise_range=(0.01, 0.04),
            noise_step=0.01,
            border_width=0.25,
        ),
        "plane": terrain_gen.MeshPlaneTerrainCfg(proportion=0.7),
    },
)


# 人工芝前提版 (2026-12-06): デプロイ先は平坦な人工芝で凹凸はほぼ無い。凹凸 30% ×
# 1〜4 cm は「自分で作った問題 (つまずき) を強い足上げ罰で解決する」過剰対応だった
# (平面のみなら対策前からほぼ転ばない実測、WALK_HANDOFF.md L 節)。足レベルの汎用外乱
# として 10% × 0.5〜2 cm (芝の継ぎ目・ラインテープ相当) だけ残す (ユーザー判断)。
PLANE_TURF_TERRAIN_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=5.0,
    num_rows=5,
    num_cols=5,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,
    curriculum=False,
    sub_terrains={
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.1,
            noise_range=(0.005, 0.02),
            noise_step=0.005,
            border_width=0.25,
        ),
        "plane": terrain_gen.MeshPlaneTerrainCfg(proportion=0.9),
    },
)


# センサアーティファクト (バイアス/EMA/ホールド) のランダム化スイッチ。
# 実機 dual_first の後退転倒対策として導入したが、これを入れた頑健化 finetune
# (2500it) では転倒が改善しなかった (2026-08-04)。原因は別 (深い履歴の内容が
# CNN の暗黙状態推定を狂わせている疑い、obs_log 解析で調査中) の可能性が高く、
# 推測ベースのノイズは run 比較の交絡源になるためデフォルト無効にする。
# analyze_real_obs.py で実機とシミュの分布差が特定できたら、実測に合わせた
# 範囲に調整して再有効化すること。
_USE_SENSOR_ARTIFACT_NOISE: bool = False

# センサ遅延 DR (2026-08-05)。通信・ドライバ由来の伝送遅延を per-env 0〜20ms で
# ランダム化する (SensorArtifactNoiseModel の遅延ステージのみを使用)。
# _USE_SENSOR_ARTIFACT_NOISE とは独立に有効化でき、対象は joint_pos /
# projected_gravity / base_ang_vel。アーティファクトノイズ有効時はそちらの cfg に統合される。
# 上限 20ms = 制御周期 1 ステップ分 (β=1.0 → 丸ごと前ステップ値)。
_USE_SENSOR_DELAY: bool = True
_SENSOR_DELAY_RANGE: tuple[float, float] = (0.0, 0.020)


# ---------------------------------------------------------------------------
# Observations (履歴バッファ構成)
# ---------------------------------------------------------------------------
# 観測を「最新コマンド」と「観測 (コマンド込み) の履歴」の 3 グループで構成する。
# HistoryActorCritic (agents/history_actor_critic.py) が MLP 入力として
# command + 履歴の直近 MLP_HISTORY_STEPS ステップ分を取り出す。
# レイアウト定義は history_layout.py に集約しており、項の追加・削除時は
# そちらと mdp/symmetry.py も更新すること。


@configclass
class K1FlatCommandCfg(ObsGroup):
    """最新の歩行コマンドのみを持つグループ (履歴なし)。"""

    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class K1FlatPolicyHistoryCfg(K1PolicyCfg):
    """Actor 用: 観測 (コマンド込み・ノイズあり) を HISTORY_LENGTH ステップ分バッファする。

    2026-08-05: 履歴グループにも velocity_commands を含める仕様に変更
    (4 ステップ MLP 履歴・100 ステップ CNN 履歴の両方にコマンド系列が入る)。
    command グループ (最新値の直接入力) は従来どおり併存する。

    ノイズは ObservationManager が履歴 push 前に適用するため、各ステップの
    ノイズは 1 度だけ引かれて履歴に固定される。

    _USE_SENSOR_ARTIFACT_NOISE が有効な場合のみ、センサ由来の項 (gyro / gravity /
    joint_pos / joint_vel) には白色ノイズに加えて SensorArtifactNoiseCfg (定数
    バイアス + EMA フィルタ + フレームホールド) を適用し、実機で観測される
    「履歴の質の劣化」に頑健にする (mdp/obs_noise_models.py 参照)。
    actions / gait_phase はデプロイ側でも内部生成の正確な値なので白色ノイズのみ・
    アーティファクトなしのまま。

    センサ遅延 DR (_USE_SENSOR_DELAY) は上記フラグと独立: joint_pos /
    projected_gravity / base_ang_vel に per-env 0〜10ms の伝送遅延 (分数ステップ線形補間) を
    入れる。アーティファクト有効時はその cfg に統合、無効時は遅延+白色ノイズ
    のみの SensorArtifactNoiseCfg でラップする。
    """

    def __post_init__(self):
        super().__post_init__()
        # グループレベルの履歴設定は全項に適用される
        self.history_length = HISTORY_LENGTH
        self.flatten_history_dim = True

        # 遅延 DR は _USE_SENSOR_ARTIFACT_NOISE と独立に制御する。
        delay_range = _SENSOR_DELAY_RANGE if _USE_SENSOR_DELAY else (0.0, 0.0)

        if _USE_SENSOR_ARTIFACT_NOISE:
            # 実機センサのアーティファクトのランダム化。白色ノイズ幅は従来の
            # K1PolicyCfg の Unoise と同値を内包させる。
            # - bias_range: 取付誤差・推定器バイアス相当 (gravity ±0.035 ≒ ±2°)
            # - filter_alpha_range: 内蔵 LPF + デプロイ側移動平均相当 (α=0.6 ≒ 5Hz@50Hz)
            # - hold_prob_range: 受信タイミングずれによる重複フレーム相当 (最大 10%)
            # - delay_range: 伝送遅延 (joint_pos / projected_gravity / base_ang_vel、独立フラグ)
            self.base_ang_vel.noise = SensorArtifactNoiseCfg(
                noise_cfg=Unoise(n_min=-0.2, n_max=0.2),
                bias_range=0.05,
                filter_alpha_range=(0.0, 0.6),
                hold_prob_range=(0.0, 0.1),
                delay_range=delay_range,
            )
            self.projected_gravity.noise = SensorArtifactNoiseCfg(
                noise_cfg=Unoise(n_min=-0.05, n_max=0.05),
                bias_range=0.035,
                filter_alpha_range=(0.0, 0.6),
                hold_prob_range=(0.0, 0.1),
                delay_range=delay_range,
            )
            self.joint_pos.noise = SensorArtifactNoiseCfg(
                noise_cfg=Unoise(n_min=-0.03, n_max=0.03),
                bias_range=0.01,
                filter_alpha_range=(0.0, 0.4),
                hold_prob_range=(0.0, 0.1),
                delay_range=delay_range,
            )
            self.joint_vel.noise = SensorArtifactNoiseCfg(
                noise_cfg=Unoise(n_min=-1.5, n_max=1.5),
                bias_range=0.2,
                filter_alpha_range=(0.0, 0.6),
                hold_prob_range=(0.0, 0.1),
            )
        elif _USE_SENSOR_DELAY:
            # 遅延のみ有効: 白色ノイズは従来の Unoise と同値を内包し、
            # バイアス/EMA/ホールドは全て無効 (= dual_first + 遅延 のみの差分)。
            self.base_ang_vel.noise = SensorArtifactNoiseCfg(
                noise_cfg=Unoise(n_min=-0.2, n_max=0.2),
                delay_range=delay_range,
            )
            self.projected_gravity.noise = SensorArtifactNoiseCfg(
                noise_cfg=Unoise(n_min=-0.05, n_max=0.05),
                delay_range=delay_range,
            )
            self.joint_pos.noise = SensorArtifactNoiseCfg(
                noise_cfg=Unoise(n_min=-0.03, n_max=0.03),
                delay_range=delay_range,
            )


@configclass
class K1FlatCriticHistoryCfg(K1CriticCfg):
    """Critic 用: 観測 (コマンド込み・ノイズなし・特権情報込み) の履歴。"""

    def __post_init__(self):
        super().__post_init__()
        self.history_length = HISTORY_LENGTH
        self.flatten_history_dim = True


@configclass
class K1FlatObservationsCfg:
    """K1 Flat 環境の観測グループ (command + actor/critic 履歴)。"""

    policy: K1FlatPolicyHistoryCfg = K1FlatPolicyHistoryCfg()
    critic: K1FlatCriticHistoryCfg = K1FlatCriticHistoryCfg()
    command: K1FlatCommandCfg = K1FlatCommandCfg()


@configclass
class K1FlatCurriculumCfg(CurriculumCfg):
    """K1 Flat 環境用のカリキュラム設定。"""

    # ステップ数が5000を超えたら、コマンドのリサンプリング時間分布の範囲を (1.0, 5.0) に変更
    command_resampling_time_range = CurrTerm(
        func=modify_command_resampling_time_range,
        params={
            "command_name": "base_velocity",
            "resampling_time_range": (1.0, 7.0),
            "num_steps": 8000 * 48,
        },
    )

    # より細かいコマンド変動に対応
    command_resampling_time_range = CurrTerm(
        func=modify_command_resampling_time_range,
        params={
            "command_name": "base_velocity",
            "resampling_time_range": (0.5, 7.0),
            "num_steps": 14000 * 48,
        },
    )

    # 線速度コマンド範囲を段階的に拡げるカリキュラム
    # 追従誤差(EMA)が threshold を下回るとステージが進む: ±0.3 → ±0.6 → ±1.0
    lin_vel_command = CurrTerm(
        func=lin_vel_command_curriculum,
        params={
            "command_name": "base_velocity",
            # 上限は ±1.5 m/s にキャップ (2026-07-21)。±1.8 は K1 の脚長では位相通りの
            # 歩容で物理的に届かず、「位相を無視した速い足踏み」で追従する崩れた歩容を
            # 誘発していた。±1.5 に抑えることで位相ロック (一致率 0.78) と速度追従が両立。
            "stages_x": [(-0.6, 0.6), (-1.2, 1.2), (-1.5, 1.5)],
            "stages_y": [(-0.5, 0.5), (-0.7, 0.7), (-0.9, 0.9)],
            # 各ステージを「本物の関門」にするための閾値。広い範囲ほど絶対誤差は出やすいので
            # わずかに緩めるが、緩めすぎると「狭い範囲を習得した時点で広い範囲のゆるい閾値も
            # 満たしてしまい」0→1→2 と一気に遷移する。実測では stage0(±0.6)の到達誤差が ~0.30、
            # その直後の ±1.2 での誤差が ~0.43、±1.8 で ~0.75。旧設定 [0.30, 0.60, 0.55] は
            # stage1/2 の閾値が「到達済みの誤差」より緩く、ゲートとして機能していなかった。
            # そこで stage1 は ±1.2 でまだ達成していない 0.34 まで締めて再学習を要求する
            # (stage0=0.30 は約500iter かけて到達する適切なゲートなので維持。
            #  最終 stage2 の値は遷移判定に使われずログ表示専用)。
            "error_threshold": [0.30, 0.39, 0.43],
            "asset_name": "robot",
            "ema_alpha": 0.026,
            "min_updates": 50,
            # ステージを進めた直後、新しい(広い)コマンド範囲が全 env に行き渡るまで
            # 誤差計測を止めて次の遷移判定を待つ。これが無いと、各 env がまだ旧範囲の
            # コマンドを保持したまま EMA が低いため、緩い次ステージ閾値を即満たして
            # 0→1→2 と一気に遷移してしまう。resampling_time_range の最大値の倍数で指定。
            "stage_cooldown_resamples": 1.5,
            # 切替直後は EMA を「閾値 × post_switch_ema_scale」で固定し、この最小ステップ数の間は
            # 計測・更新・判定を止める。hold 明けも高い値から減衰させることで、運良く低い誤差を
            # 1 回引いただけで即次ステージへ進む(一気な遷移)のを確実に防ぐ。
            "post_switch_hold_steps": 500,
            "post_switch_ema_scale": 2.0,
        },
    )

    # 学習後半に「レンジ端の組み合わせコマンド」を段階導入するカリキュラム。
    # 上位の最適制御プランナはコマンド範囲の上限付近を多用するが、一様サンプリングでは
    # vx・vy 同時上限 + 大旋回のような corner がほぼ出ず、その領域や極端なコマンド間の
    # 遷移で転倒していた。extreme_prob の確率で「|v| ∈ [0.7*max, max] (符号ランダム) +
    # 飽和 yaw を作る heading」を引かせ、ランプ完了後はリサンプリングも速めて
    # 極端コマンド間の遷移にも晒す (ExtremeVelocityCommand 参照)。
    # num_steps / ramp_steps は「学習イテレーション数」基準 (--max_iterations と同じ単位)。
    # 関数内部で common_step_counter ÷ 48 (rsl_rl_ppo_cfg の num_steps_per_env) で換算する。
    # NOTE: resume 時は 0 から数え直すので、即時有効化するなら num_steps を override で 0 に。
    extreme_commands = CurrTerm(
        func=extreme_command_curriculum,
        params={
            "command_name": "base_velocity",
            "num_steps": 10000,    # このイテレーション数を超えたら extreme 導入開始
            "ramp_steps": 2000,    # このイテレーション数かけて 0 → extreme_prob へ線形導入
            "extreme_prob": 0.35,
            "extreme_frac": 0.7,
            "resampling_time_range": (0.8, 8.0),
        },
    )

    # push_robot を段階的に強くするカリキュラム
    # 初期値 (EventCfg): interval 7-10s, vel ±0.5 → ±0.5
    push_robot_stage1 = CurrTerm(
        func=modify_push_robot,
        params={
            "term_name": "push_robot",
            "num_steps": 6000 * 48,
            "interval_range_s": (4.0, 8.0),
            "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "roll": (-0.02, 0.02), "pitch": (-0.02, 0.02)},
        },
    )
    # push_robot_stage2 = CurrTerm(
    #     func=modify_push_robot,
    #     params={
    #         "term_name": "push_robot",
    #         "num_steps": 16000,
    #         "interval_range_s": (3.0, 8.0),
    #         "velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "roll": (-0.3, 0.3), "pitch": (-0.3, 0.3)},
    #     },
    # )

@configclass
class K1FlatEnvCfg(K1RoughEnvCfg):
    curriculum: K1FlatCurriculumCfg = K1FlatCurriculumCfg()
    # 観測を「最新コマンド + 履歴バッファ」構成に置き換える (上記参照)
    observations: K1FlatObservationsCfg = K1FlatObservationsCfg()

    def __post_init__(self):
        super().__post_init__()

        # 地面との摩擦ランダム化を広げる (2026-08-04): (0.4-0.8 / 0.2-0.6) → 0.3〜1.5。
        # 地形マテリアルは摩擦 1.0 × multiply 結合なので、足側マテリアルの値が
        # そのまま実効摩擦になる。make_consistent=True で dynamic ≤ static を保証。
        self.events.physics_material.params["static_friction_range"] = (0.3, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.3, 1.0)
        self.events.physics_material.params["make_consistent"] = True

        # --- リンク物性ランダム化 (2026-08-04) ---
        # 各リンクの質量を 0.5〜1.5 倍でランダム化 (startup で env 毎に1度)。
        # recompute_inertia=True で慣性も質量比に追従 (default × 質量比)。
        # NOTE: 標準の randomize_rigid_body_mass は default 値基準で書き直すため、
        #       Trunk だけの add_base_mass (±1.5kg) はこの全リンクスケールに上書きされて
        #       意味を失う。×0.5〜1.5 は ±1.5kg より広い DR なので add_base_mass は無効化。
        self.events.add_base_mass = None
        self.events.randomize_link_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "mass_distribution_params": (0.9, 1.1),
                "operation": "scale",
                "distribution": "uniform",
                "recompute_inertia": True,
            },
        )
        # 各リンクの慣性を質量とは独立に 0.7〜1.3 倍でランダム化 (自作イベント)。
        # 上の mass ランダム化の後に実行され合成される (最終慣性 = default × 質量比 × 本倍率)。
        self.events.randomize_link_inertia = EventTerm(
            func=randomize_rigid_body_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "inertia_distribution_params": (0.9, 1.1),
            },
        )

        # 環境毎に歩行周波数オフセットを ±0.05 Hz の範囲でランダム化 (startup で1度だけ)。
        # 基本周波数はコマンド速度に応じて線形遷移し (rough_env_cfg._PHASE_FREQ_PARAMS 参照)、
        # このオフセットがそれに常時加算される。phase_obs / feet_phase が自動で参照する。
        self.events.randomize_phase_freq = EventTerm(
            func=randomize_phase_freq_offset,
            mode="startup",
            params={
                "offset_range": (-0.05, 0.05),
            },
        )

        # Flat terrain
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        # 軽い凹凸のみの地面 (段差・坂道なし)
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = NOISY_FLAT_TERRAIN_CFG
        self.scene.terrain.max_init_terrain_level = None
        # No height scan
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        # No terrain curriculum
        self.curriculum.terrain_levels = None

        # Flat では脚部の接触ペナルティ (undesired_contacts) は不要なので削除する。
        # これにより接触センサで読む必要があるのは足 (.*_foot_link: 着地系報酬/air_time) と
        # 胴体 (Trunk: base_contact 終了判定) だけになるので、センサも 2 部位に絞り収集を更に軽くする。
        # NOTE: rough は undesired_contacts (股関節/すね) を使うため velocity_env_cfg 側のセンサ
        #       (足+股関節+すね+胴体) は据え置き、ここ (flat) でのみ上書きする。
        # NOTE: dribble の足-ボール接触は専用センサ (contact_balls_left/right, SoccerBall フィルタ)
        #       を使っており、この contact_forces とは独立なので影響しない。
        self.rewards.undesired_contacts = None
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/(Trunk|.*_foot_link)"

        # Rewards
        # 速度追従の「粗い」項を追加する
        # 既存の track_lin_vel_xy_exp は std=0.25 と鋭く、誤差が ~0.4 m/s を超えると
        # exp(-err²/std²) が飽和して勾配が消える。これにより速度コマンドのカリキュラム上端
        # (±1.8 など) でロボットが追従を諦め、その場足踏みの局所最適に落ちていた。
        # 鋭い項 (重み 3.5) はそのまま残しつつ、std を広げた同じ報酬を小さい重みで加算する。
        # 誤差 0.8 m/s でも exp(-0.64/0.36)=0.17 と勾配が残り「もっと速く」の信号が生きる一方、
        # 誤差が小さい領域では鋭い項が支配して追従精度を保つ。
        # 重みはコマンド依存位相周波数の導入時に 15 サイクルのチューニングで決定 (2026-07)。
        # 目的: track_lin_vel_xy_coarse と track_ang_vel_z_exp の正規化スコア (÷weight) を
        # 両立させ調和平均を最大化。3seed 検証で (sharp, coarse, ang) = (1.5, 2.4, 4.2) が
        # 平均 0.554 / 最悪 0.534 でベスト。coarse↑はカリキュラム最終段階 (±1.8 m/s) 到達に
        # 必須、sharp は 1.5 未満に下げるとカリキュラムが進まない、ang は coarse に対し
        # 比率 ~1.75 を外れるとどちらかが崩れる (ang=3.8/coarse=2.0 で lin 崩壊を確認)。
        self.rewards.track_lin_vel_xy_coarse = RewTerm(
            func=mdp.track_lin_vel_xy_yaw_frame_exp,
            weight=2.4,
            params={"command_name": "base_velocity", "std": 0.5},
        )
        # 4.2→4.8 (2026-07-21 h06): 旋回重視の要望に伴い増量。±1.5 キャップ+位相 w1.5 の
        # 構成では lin と競合せず err_yaw 0.82→0.76 に改善。
        self.rewards.track_ang_vel_z_exp.weight = 4.8
        # 上体の傾き抑制 (2026-07-28〜29 l/m系列): flat_orientation_l2 はデフォルト -20
        # (rough_env_cfg) のまま。-40 をフルパイプラインに入れると extreme 期に lin 追従が
        # 崩壊する (m01: -40固定, m02: extreme期に-20へ緩和するカリキュラム、いずれも失敗)。
        # 実証済みレシピは「フルパイプライン 20000it (このconfigのまま) → extreme無効の
        # 通常分布で flat_orientation_l2=-40 を override して +2500it の仕上げ学習」(m04):
        #   傾き -34%、lin/位相/振動/extreme頑健性は全て維持。詳細は
        #   scripts/rsl_rl/phase_freq_weight_tuning.md の l/m 系列を参照。

        # 上体(頭部)振動抑制 (2026-07-24〜25 j/k系列): 頭は Trunk 剛結合のため、Trunk の
        # roll/pitch 回転が頭の振動の支配項 (振動proxy 0.51 (rad/s)² で lin_vel_z の20倍)。
        # NOTE: -0.75 (j02) は 5000it 検証では追従低下ノイズ内だったが、フルパイプライン
        # (k01) では extreme 期に corner コマンドの激しい体幹運動とペナルティが競合し、
        # lin 追従が漸減崩壊 (0.74→0.53)。-0.5 + base_ang_acc_l2 の組み合わせ (j03 相当)
        # に緩めて追従と両立させる。
        self.rewards.ang_vel_xy_l2.weight = -0.5
        self.rewards.lin_vel_z_l2.weight = -0.8
        self.rewards.action_rate_l2.weight = -0.5
        self.rewards.dof_acc_l2.weight = -1.0e-6
        self.rewards.feet_air_time.weight = 0.2
        self.rewards.feet_air_time.params["threshold"] = 0.4
        self.rewards.dof_torques_l2.weight = -5.0e-5
        self.rewards.dof_torques_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_Hip_.*", ".*_Ankle_.*"]
        )
        # 重心(全身CoM)位置の jerk ペナルティ: CoM 速度の二階差分 (≒躍度) の二乗ノルムを罰する。
        # 体重移動の急変(カクつき)を抑え、滑らかな重心移動を促す。
        # jerk は dt² で割るため値が大きくなりやすい。重みは dof_acc_l2 (-1e-6) と同程度の桁から開始し、
        # reward logger で他項と桁を合わせて要チューニング。
        self.rewards.com_jerk_l2 = RewTerm(
            func=com_jerk_l2,
            weight=-1.0e-6,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        # base 高さの目標追従ペナルティ (上下動抑制, 2026-08-01 q系列)。
        # lin_vel_z (速度ペナルティ) は歩容の構造的下限 0.0226 で飽和し増量無効だったため、
        # 高さ「位置」の偏差を直接罰して vaulting の振幅自体を縮める。
        # weight=0.0 でパイプラインでは無効。仕上げ resume で override して使う
        # (その際 minimum_height の閾値 0.54 が目標 0.53 と干渉するので
        #  rewards.base_height_penalty.params.min_height=0.48 も同時に override すること)。
        self.rewards.base_height_track = RewTerm(
            func=mdp.base_height_l2,
            weight=0.0,
            params={"target_height": 0.53},
        )
        # Trunk 角加速度ペナルティ (頭部振動抑制)。頭は Trunk 剛結合なので、頭の振動 =
        # Trunk の回転ジッタ。ang_vel_xy_l2 が取りこぼす高周波成分を抑える。
        # j01 (この項なし) は追従 0.577 まで低下、j02 (あり) は 0.591 と同じ振動低減で
        # 追従を保った → 減衰を「角加速度側」で受け持たせる方が追従と両立する。
        self.rewards.base_ang_acc_l2 = RewTerm(
            func=base_ang_acc_l2,
            weight=-1.0e-5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        # ガニ股対策 (2026-07-13): 左右 Hip_Yaw が外向きに開いた歩容になったため、
        # Hip_Yaw の偏差を独立項に分離して強く罰する。joint_deviation_hip (rough 側で
        # Yaw+Roll 合算 weight=-0.10) は Roll のみに変更。旧挙動は
        # joint_deviation_hip_yaw.weight=-0.10 と等価なので、重みだけで新旧比較できる。
        self.rewards.joint_deviation_hip.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_Hip_Roll"]
        )
        # weight は -0.1/-0.5/-1.0/-2.0 の比較で決定: -1.0 で Σ|yaw| 0.33→0.107 rad
        # (67%減) かつ追従スコアはむしろ向上。-2.0 は lin 追従が崩れるため過剰。
        self.rewards.joint_deviation_hip_yaw = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_Hip_Yaw"])},
        )

        # 速度コマンドは連続一様サンプリング + extreme corner サンプリング対応版。
        # extreme_prob=0.0 (既定) では UniformVelocityCommand と同一挙動で、
        # extreme_commands カリキュラムが学習後半 (10000 iter〜) に prob を上げる。
        # lin_vel_x / lin_vel_y の範囲は lin_vel_command カリキュラムが段階的に拡張する。
        prev = self.commands.base_velocity
        self.commands.base_velocity = ExtremeVelocityCommandCfg(
            asset_name=prev.asset_name,
            resampling_time_range=prev.resampling_time_range,
            rel_standing_envs=prev.rel_standing_envs,
            rel_heading_envs=prev.rel_heading_envs,
            heading_command=prev.heading_command,
            heading_control_stiffness=prev.heading_control_stiffness,
            debug_vis=prev.debug_vis,
            ranges=ExtremeVelocityCommandCfg.Ranges(
                lin_vel_x=prev.ranges.lin_vel_x,
                lin_vel_y=prev.ranges.lin_vel_y,
                ang_vel_z=(-1.0, 1.0),
                heading=(-math.pi, math.pi),
            ),
        )

@configclass
class K1FlatGoalkeeperCfg(K1FlatEnvCfg):
    """横移動特化 (ゴールキーパー) 用の FlatEnv 派生設定 (2026-08-17)。

    ゴール前の横っ飛びの代わりに「速いサイドステップ」で守るキーパー用ポリシーを
    作る。観測レイアウトは K1FlatEnvCfg と完全に同一 (policy 入力の変更なし) なので、
    既存の C++ デプロイスタックとモデル形状をそのまま使える。

    通常 FlatEnv との違い:

    * 速度カリキュラム: x は全ステージ ±0.7 固定、y を ±0.9 → ±1.2 → ±1.5 と拡張
      (通常版と x/y の役割を反転)。学習済み Flat ポリシー (y ±0.9 習得済み) からの
      warm-start を前提に stage0 を ±0.9 から始める。
    * コマンドサンプリング: LateralVelocityCommand で確率 lateral_prob により
      「|vy| 上端域 + vx 縮小域」の横重視コマンドを混ぜる。
    * extreme corner カリキュラム: warm-start 前提で 5000 iter から導入 (通常版 10000)。
    * Hip_Roll 偏差ペナルティ緩和: 横 1.5 m/s のサイドステップは股関節 roll の
      大きな外転を要するため -0.10 → -0.02 に弱める (Hip_Yaw の -1.0 は据え置き、
      足先はゴールライン正面向きを保つ)。

    使い方 (既存 Flat ポリシーから warm-start)::

        torchrun --standalone --nproc_per_node=2 train.py \\
            --task Isaac-Velocity-Flat-Goalkeeper --headless --distributed \\
            --num_envs 2048 --resume --load_run <既存run名> --reset_noise_std 0.05
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 速度カリキュラム: y 主体に置き換え ---
        # 閾値は通常版の実測知見 (±0.9 到達誤差 ~0.30 / 拡張直後 +0.1 程度) を流用。
        # 最終ステージの値は遷移判定に使われずログ表示専用。
        self.curriculum.lin_vel_command.params["stages_x"] = [
            (-0.7, 0.7),
            (-0.7, 0.7),
            (-0.7, 0.7),
        ]
        self.curriculum.lin_vel_command.params["stages_y"] = [
            (-0.9, 0.9),
            (-1.2, 1.2),
            (-1.5, 1.5),
        ]
        self.curriculum.lin_vel_command.params["error_threshold"] = [0.30, 0.38, 0.45]

        # --- コマンドを横重視サンプリング版に差し替え ---
        # 4 割の resample で |vy| ∈ [0.6*max, max] + vx 縮小域を引く。残り 6 割は
        # 通常の一様 (+学習後半は extreme corner) サンプリングで全域をカバーする。
        prev = self.commands.base_velocity
        self.commands.base_velocity = LateralVelocityCommandCfg(
            asset_name=prev.asset_name,
            resampling_time_range=prev.resampling_time_range,
            rel_standing_envs=prev.rel_standing_envs,
            rel_heading_envs=prev.rel_heading_envs,
            heading_command=prev.heading_command,
            heading_control_stiffness=prev.heading_control_stiffness,
            debug_vis=prev.debug_vis,
            ranges=LateralVelocityCommandCfg.Ranges(
                lin_vel_x=prev.ranges.lin_vel_x,
                lin_vel_y=prev.ranges.lin_vel_y,
                ang_vel_z=prev.ranges.ang_vel_z,
                heading=prev.ranges.heading,
            ),
            lateral_prob=0.4,
            lateral_frac=0.6,
            lateral_x_scale=0.4,
        )
        # warm-start なので最初から短めの再サンプリング周期でキーパー的な
        # 反応 (コマンド急変) に晒す。段階短縮カリキュラムは不要なので無効化。
        self.commands.base_velocity.resampling_time_range = (1.0, 7.0)
        self.curriculum.command_resampling_time_range = None

        # --- extreme corner: warm-start 前提で早めに導入 ---
        # x±0.7 + y±1.5 同時上端のような corner はキーパーの主要動作なので
        # 5000 iter から 2000 iter かけて導入する (num_steps/ramp_steps は iteration 基準)。
        self.curriculum.extreme_commands.params["num_steps"] = 5000
        self.curriculum.extreme_commands.params["ramp_steps"] = 2000

        # --- Hip_Roll 偏差ペナルティ緩和 (横ステップの外転を許す) ---
        self.rewards.joint_deviation_hip.weight = -0.02


@configclass
class K1FlatFastCfg(K1FlatEnvCfg):
    """通常歩行の高速実験版: x ±1.8 m/s + 最大ケイデンス 2.5 Hz (2026-08-20)。

    通常版 FlatEnv は「2.0 Hz ケイデンスでは ±1.8 m/s に脚長的に歩幅が届かず、
    位相を無視した崩れた歩容になる」ため x を ±1.5 にキャップした経緯がある
    (rough_env_cfg の lin_vel_command カリキュラム参照)。ゴールキーパー高速版
    (K1FlatGoalkeeperFastCfg, y ±1.8 + 2.5 Hz) で「ケイデンスを上げて歩数で稼ぐ」
    戦略が機能したので、同じ手法を前後方向に適用して ±1.8 m/s を再挑戦する。

    K1FlatEnvCfg との違い:

    * 位相周波数マッピング: 高速側を 2.0 → 2.5 Hz に引き上げ (1.0 m/s 以下 1.8 Hz は
      共通、1.8 m/s で 2.5 Hz 到達、以降同傾きで外挿)。obs (policy/critic) と
      feet_phase 報酬の 3 箇所を同時に上書きし、位相積分の整合を保つ。
    * 速度カリキュラム: x ±1.5 → ±1.8 の 1 段拡張 (±1.5 習得済みポリシーからの
      warm-start 前提)。y は ±0.9 固定のまま。
    * extreme corner: 既存ポリシーが ±1.5 で頑健化済みの warm-start 前提で
      3000 iter から導入。
    * 再サンプリング周期は最初から (1.0, 7.0) の短周期 (段階短縮カリキュラム不要)。

    使い方 (既存 Flat ポリシーから warm-start)::

        torchrun --standalone --nproc_per_node=2 train.py \\
            --task Isaac-Velocity-Flat-Fast --headless --distributed \\
            --num_envs 2048 --resume --load_run <既存run名> --reset_noise_std 0.05

    NOTE: デプロイ時は C++ 側 cmd_phase_freq() の高速側周波数も 2.5 Hz に
    合わせること (k1_constants_isaaclab.hpp)。
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 位相周波数マッピング: 高速側 2.5 Hz ---
        # 位相アキュムレータは obs/reward のどちらが先に呼ばれても同じ周波数で
        # 積分されるよう、params を持つ全 3 項を同じ値で上書きする。
        fast_phase_freq = {
            "low_speed": 1.0,
            "high_speed": 1.8,
            "low_freq": 1.8,
            "high_freq": 2.5,
        }
        self.observations.policy.gait_phase.params.update(fast_phase_freq)
        self.observations.critic.gait_phase.params.update(fast_phase_freq)
        self.rewards.feet_phase.params.update(fast_phase_freq)

        # --- 速度カリキュラム: x ±1.5 開始 → ±1.8 (y は ±0.9 固定) ---
        self.curriculum.lin_vel_command.params["stages_x"] = [
            (-1.5, 1.5),
            (-1.8, 1.8),
        ]
        self.curriculum.lin_vel_command.params["stages_y"] = [
            (-0.9, 0.9),
            (-0.9, 0.9),
        ]
        # stage0 閾値は ±1.5 習得済み実測 (~0.43)。最終値はログ表示専用。
        self.curriculum.lin_vel_command.params["error_threshold"] = [0.43, 0.55]

        # --- extreme corner: warm-start 前提で前倒し ---
        self.curriculum.extreme_commands.params["num_steps"] = 3000
        self.curriculum.extreme_commands.params["ramp_steps"] = 1500

        # --- 再サンプリング周期: 最初から短周期 ---
        self.commands.base_velocity.resampling_time_range = (1.0, 7.0)
        self.curriculum.command_resampling_time_range = None


@configclass
class K1FlatFast2Cfg(K1FlatFastCfg):
    """通常歩行のさらなる高速版: x ±2.0 m/s + 最大ケイデンス 2.8 Hz (2026-08-24)。

    K1FlatFastCfg (±1.8 / 2.5 Hz, run 2026-08-20_08-58-47) で「ケイデンス引き上げで
    歩数を稼ぐ」戦略が ±1.8 で機能した (err 1.00) ので、同じ手法をもう 1 段押し進める。

    K1FlatFastCfg との違い:

    * 位相周波数マッピング: 1.0 m/s 以下 1.8 Hz は共通、高速側アンカーを
      1.8 m/s→2.5 Hz から 2.0 m/s→2.8 Hz へ変更 (中間 1.8 m/s では 2.6 Hz と
      旧マッピングより +0.1 Hz、以降同傾き 1.0 Hz/(m/s) で外挿)。
    * 速度カリキュラム: x ±1.8 開始 → ±2.0 の 1 段拡張 (±1.8 習得済みポリシー
      2026-08-20_08-58-47/model_44994 からの warm-start 前提)。y は ±0.9 固定。

    使い方 (±1.8 高速ポリシーから warm-start)::

        torchrun --standalone --nproc_per_node=2 train.py \\
            --task Isaac-Velocity-Flat-Fast2 --headless --distributed \\
            --num_envs 2048 --resume --load_run 2026-08-20_08-58-47 \\
            --checkpoint model_44994.pt --reset_noise_std 0.05

    NOTE: デプロイ時は C++ 側 cmd_phase_freq() の高速側アンカーも
    (2.0 m/s, 2.8 Hz) に合わせること (k1_constants_isaaclab.hpp)。
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 位相周波数マッピング: 高速側 2.0 m/s で 2.8 Hz ---
        fast2_phase_freq = {
            "low_speed": 1.0,
            "high_speed": 2.0,
            "low_freq": 1.8,
            "high_freq": 2.8,
        }
        self.observations.policy.gait_phase.params.update(fast2_phase_freq)
        self.observations.critic.gait_phase.params.update(fast2_phase_freq)
        self.rewards.feet_phase.params.update(fast2_phase_freq)

        # --- 速度カリキュラム: x ±1.8 開始 → ±2.0 (y は ±0.9 固定) ---
        self.curriculum.lin_vel_command.params["stages_x"] = [
            (-1.8, 1.8),
            (-2.0, 2.0),
        ]
        self.curriculum.lin_vel_command.params["stages_y"] = [
            (-0.9, 0.9),
            (-0.9, 0.9),
        ]
        # stage0 閾値は ±1.8 習得済み実測 (~0.55)。最終値はログ表示専用。
        self.curriculum.lin_vel_command.params["error_threshold"] = [0.55, 0.65]


@configclass
class K1FlatStrideCfg(K1FlatEnvCfg):
    """歩幅誘導で高速化する通常歩行 (2026-08-25): 周期は通常 (最大 2.0 Hz) のまま x ±1.8 m/s。

    2.5 Hz 以上のケイデンスは実機では無理があるため (ユーザー判断)、周波数マッピングは
    K1FlatEnvCfg のまま変えず、歩幅を伸ばす方向で ±1.8 m/s を狙う。

    K1FlatEnvCfg との違い:

    * ``feet_stride_length`` 報酬 (mdp/rewards.py): コマンド速度と位相周波数から決まる
      目標歩幅 L = |v|/(2f) に、コマンド方向の左右足距離を位相追従させる。
      速度ゲート 0.6→1.0 m/s で低速歩容には影響させない。位相パラメータは
      obs / feet_phase と同一 (_PHASE_FREQ_PARAMS 経由)。
    * ``base_height_penalty`` の閾値 0.53 → 0.50: 歩幅が伸びると両脚支持期に CoM が
      必ず沈むため、既定の床が歩幅拡張を直接罰してしまう。
    * 速度カリキュラム x ±1.5 → ±1.8 (K1FlatFastCfg と同じ 1 段拡張、±1.5 習得済み
      ポリシーからの warm-start 前提)、extreme 3000/1500、再サンプリング (1.0, 7.0)。
    * Metrics/base_velocity/stride_touchdown (着地時実測歩幅) で効果を検証する。

    使い方 (2.0 Hz 世代の Flat ポリシーから warm-start)::

        torchrun --standalone --nproc_per_node=2 train.py \\
            --task Isaac-Velocity-Flat-Stride --headless --distributed \\
            --num_envs 2048 --resume --load_run 2026-08-10_03-07-48 \\
            --checkpoint model_34995.pt --reset_noise_std 0.05
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 歩幅誘導報酬 ---
        # プローブ結果 (2026-08-25, model_34995 から 300-600it):
        #   * σ=0.08 では現状歩幅 (0.17m) が目標 (0.39m@1.5m/s) から遠すぎて勾配ゼロ → σ=0.25。
        #   * weight 0.6/2.0/4.0/8.0 単独では歩幅 +12%/600it の漸進のみ。
        #   * 直接計測 (measure_stride.py) で、ベース方策は 1.8m/s 指令時に実速度の半分以上を
        #     接地中の足の滑り (0.38m/s) で稼いでいると判明 → feet_slide を -0.5→-8.0 に
        #     強化 (下記) してチートの旨味を消すと、600it で歩幅 +11%/滑り -31%/実速度 +5%。
        self.rewards.feet_stride_length = RewTerm(
            func=feet_stride_length,
            weight=4.0,
            params={
                "command_name": "base_velocity",
                "sigma": 0.25,
                "gate_low_speed": 0.6,
                "gate_high_speed": 1.0,
                **{k: self.rewards.feet_phase.params[k] for k in ("low_speed", "high_speed", "low_freq", "high_freq")},
            },
        )

        # --- 足の滑り (スケーティング) 抑制: デッドバンド版に置換 (2026-08-31) ---
        # 経緯: 素の feet_slide -8.0 は extreme 導入前は最良 (滑り -48%) だが extreme 導入後
        # に 1.8m/s 追従を放棄 (実速度 0.76)。-4.0 は追従維持で滑り -35% (2026-08-30)。
        # ただし一律罰は着地・蹴り出しの自然な足の動きにも課金され「接地を短くする」圧に
        # なり歩幅を妨げる (ユーザー観察: 大股歩行は接地時間が長い) ため、閾値 0.15 m/s
        # 以下を無罰にするデッドバンド版へ置換。重みは本物のスケーティングに対して強め。
        self.rewards.feet_slide = RewTerm(
            func=feet_slide_deadband,
            weight=-4.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot_link"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot_link"),
                "v_thresh": 0.15,
            },
        )

        # --- 大歩幅時の CoM 沈み込みを許容 ---
        self.rewards.base_height_penalty.params["min_height"] = 0.50

        # --- 速度カリキュラム: x ±1.5 開始 → ±1.8 (y は ±0.9 固定) ---
        self.curriculum.lin_vel_command.params["stages_x"] = [
            (-1.5, 1.5),
            (-1.8, 1.8),
        ]
        self.curriculum.lin_vel_command.params["stages_y"] = [
            (-0.9, 0.9),
            (-0.9, 0.9),
        ]
        self.curriculum.lin_vel_command.params["error_threshold"] = [0.43, 0.55]

        # --- extreme corner: warm-start 前提で前倒し ---
        self.curriculum.extreme_commands.params["num_steps"] = 3000
        self.curriculum.extreme_commands.params["ramp_steps"] = 1500

        # --- 再サンプリング周期: 最初から短周期 ---
        self.commands.base_velocity.resampling_time_range = (1.0, 7.0)
        self.curriculum.command_resampling_time_range = None


@configclass
class K1FlatStanceCfg(K1FlatEnvCfg):
    """接地重視版 (2026-09-04): stance_ratio 拡大 + 両足空中の禁止で速度追従率を最大化する。

    経緯: 歩幅誘導路線 (K1FlatStrideCfg) は歩幅 +17% を達成したが上体の揺れが増え、
    ユーザー判断で放棄。odometry の関係で空中区間 (フライト期) は不要どころか有害。
    直接計測ではベース方策も高速域で遊脚 0.32s/周期 0.5s の実質ランニングになっていた。

    K1FlatEnvCfg との違い:

    * ``feet_phase`` の stance_ratio 0.50 → 0.55: 位相スケジュール上、両足接地の
      重なり (double support) が各歩に必ず入り、フライト期がスケジュールから消える。
    * ``no_fly`` 報酬 (both_feet_not_in_contact): 両足同時空中を直接罰する。
      NOTE: 関数が内部で -1 を返すので weight は正 (+1.0) がペナルティになる。
    * extreme corner 3000/1500・再サンプリング (1.0, 7.0) は warm-start 前提の
      最近の系譜と同じ。速度カリキュラムはベースのまま (±1.5、歩幅拡大は目的外)。

    使い方 (ベース系譜 model_34995 から warm-start)::

        torchrun --standalone --nproc_per_node=2 train.py \\
            --task Isaac-Velocity-Flat-Stance --headless --distributed \\
            --num_envs 2048 --resume --load_run 2026-08-10_03-07-48 \\
            --checkpoint model_34995.pt --reset_noise_std 0.05
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 接地時間の拡大: stance_ratio 0.50 → 0.60 ---
        # 1000it プローブ (2026-09-04, 34995 起点・extreme 有効): 0.55/0.60 とも err 0.95 で
        # 追従は同等、フライト削減は 0.60 が上 (fly% 9.4 vs 6.6 @1.5m/s) → 0.60 採用。
        self.rewards.feet_phase.params["stance_ratio"] = 0.60

        # --- 両足空中 (フライト期) の直接禁止 ---
        # weight は追従とのトレードオフ (1000it プローブ, fly% は 1.5m/s 指令の実測):
        #   w1: err 0.95 / fly 6.6%、w4: err 1.00 / fly 2.8%、w8: err 1.07 / fly 0.9%。
        # 追従優先の方針 (ユーザー指示) で w4 を採用。長回しで fly はさらに漸減する傾向。
        self.rewards.no_fly = RewTerm(
            func=both_feet_not_in_contact,
            weight=4.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot_link")},
        )

        # --- extreme corner: warm-start 前提で前倒し ---
        self.curriculum.extreme_commands.params["num_steps"] = 3000
        self.curriculum.extreme_commands.params["ramp_steps"] = 1500

        # --- 再サンプリング周期: 最初から短周期 ---
        self.commands.base_velocity.resampling_time_range = (1.0, 7.0)
        self.curriculum.command_resampling_time_range = None


@configclass
class K1FlatStanceFastCfg(K1FlatStanceCfg):
    """接地重視版の x ±1.8 m/s 拡張 (2026-09-07)。

    K1FlatStanceCfg (sr0.60 + no_fly4, 採用 2026-09-04_13-50-47/model_41000) の設定は
    そのままに、速度カリキュラムだけ x ±1.5 → ±1.8 の 1 段拡張を足す。周期は通常
    マッピング (最大 2.0 Hz) のまま。フライト禁止下では速度 ≈ 歩幅×ケイデンスに
    上限があるため、±1.8 にどこまで届くかは実測で判断する。

    使い方 (Stance 採用 ckpt から warm-start)::

        torchrun --standalone --nproc_per_node=2 train.py \\
            --task Isaac-Velocity-Flat-Stance-Fast --headless --distributed \\
            --num_envs 2048 --resume --load_run 2026-09-04_13-50-47 \\
            --checkpoint model_41000.pt --reset_noise_std 0.05
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 速度カリキュラム: x ±1.5 開始 → ±1.8 (y は ±0.9 固定) ---
        self.curriculum.lin_vel_command.params["stages_x"] = [
            (-1.5, 1.5),
            (-1.8, 1.8),
        ]
        self.curriculum.lin_vel_command.params["stages_y"] = [
            (-0.9, 0.9),
            (-0.9, 0.9),
        ]
        # stage0 閾値は ±1.5 習得済み実測 (extreme 下 err ~0.95)。最終値はログ表示専用。
        self.curriculum.lin_vel_command.params["error_threshold"] = [0.43, 0.55]


@configclass
class K1FlatStancePlaneCfg(K1FlatStanceCfg):
    """接地重視版の平面特化・±2.0 m/s 挑戦 (2026-09-09, 案1+案2)。

    実機デプロイは完全平面のみという運用実態に基づき、学習分布をデプロイに寄せて
    保守性の分の余力を最高速度に回す。±1.5 学習の Stance 採用ポリシー (model_41000)
    は実機/mujoco の平面では ~1.8 m/s まで追従できており、sim の過酷分布
    (凹凸 0.7 + 摩擦 0.3〜) が上限を下げていた。

    K1FlatStanceCfg との違い:

    * 地形: 凹凸 0.7/平面 0.3 → **平面 0.7/凹凸 0.3** (凹凸は頑健性と足上げの保険)。
    * 摩擦 DR: (0.3, 1.0) → **(0.6, 1.0)** (実機の乾いた平面相当に整合)。
    * 速度カリキュラム: x ±1.5 → ±1.8 → ±2.0 の 2 段拡張。
    * 高速域限定の保守ペナルティ緩和 (速度ゲート 1.5→1.8 m/s):
      - base_height_penalty の床 0.53 → 高速時 0.48 (大股時の CoM 沈み許容)
      - feet_parallel_to_ground を高速時 0.5 倍に減衰 (蹴り出しのつま先角度許容)
    * クリアランス系は feet_air_time のみ (foot_clearance_ji は不採用: ユーザー方針)。

    使い方 (Stance 採用 ckpt から warm-start)::

        torchrun --standalone --nproc_per_node=2 train.py \\
            --task Isaac-Velocity-Flat-Stance-Plane --headless --distributed \\
            --num_envs 2048 --resume --load_run 2026-09-04_13-50-47 \\
            --checkpoint model_41000.pt --reset_noise_std 0.05
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 地形: 平面重視 ---
        self.scene.terrain.terrain_generator = PLANE_HEAVY_TERRAIN_CFG

        # --- 摩擦 DR: 実機の平面に整合 ---
        self.events.physics_material.params["static_friction_range"] = (0.6, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.6, 1.0)

        # --- 速度カリキュラム: x ±1.5 → ±1.8 → ±2.0 (y は ±0.9 固定) ---
        self.curriculum.lin_vel_command.params["stages_x"] = [
            (-1.5, 1.5),
            (-1.8, 1.8),
            (-2.0, 2.0),
        ]
        self.curriculum.lin_vel_command.params["stages_y"] = [
            (-0.9, 0.9),
            (-0.9, 0.9),
            (-0.9, 0.9),
        ]
        self.curriculum.lin_vel_command.params["error_threshold"] = [0.43, 0.55, 0.65]

        # --- 高速域限定の保守ペナルティ緩和 ---
        self.rewards.base_height_penalty.params.update({
            "min_height_high": 0.48,
            "gate_low_speed": 1.5,
            "gate_high_speed": 1.8,
        })
        self.rewards.feet_parallel_to_ground.params.update({
            "gate_low_speed": 1.5,
            "gate_high_speed": 1.8,
            "gate_high_scale": 0.5,
        })


@configclass
class K1FlatStancePlanePolishCfg(K1FlatStancePlaneCfg):
    """Stance-Plane ポリシー (2026-09-09_18-32-40/model_50999) 用の省エネ・姿勢仕上げ (2026-09-11)。

    K1FlatImprovePostureCfg の仕上げレシピを Stance-Plane 環境 (平面 0.7・摩擦 0.6-1.0・
    stance_ratio 0.60・no_fly・±2.0) の上に移植したもの。旧 Posture タスクをそのまま使うと
    接地スケジュール・地形分布・速度レンジが食い違い、方策の核を壊すため専用化する。

    K1FlatStancePlaneCfg との違い:

    * joint_power_l2 追加: ±1.5 調整値 -3e-5 はパワー∝速度² で ±1.8 実効約 2 倍だった
      教訓 (2026-08-22) に従い、±2.0 では -1.5e-5 を既定とする (プローブで確認)。
    * flat_orientation_l2 -20 → -30: 仕上げ resume での増量は安全実績あり (-40 は
      ±1.8 高速版で追従を落とさなかったが効果も薄かったため中間の -30)。
    * カリキュラムを学習終了時点の状態に固定 (resume で 0 から再進行させない):
      lin_vel ±2.0/±0.9 固定、extreme 即時 α=1、push は stage1 相当の強状態。

    使い方::

        torchrun --standalone --nproc_per_node=2 train.py \\
            --task Isaac-Velocity-Flat-Stance-Plane-Polish --headless --distributed \\
            --num_envs 2048 --resume --load_run 2026-09-09_18-32-40 \\
            --checkpoint model_50999.pt --reset_noise_std 0.05
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 機械パワー (torque * joint_vel)² の抑制 ---
        self.rewards.joint_power_l2 = RewTerm(
            func=joint_power_l2,
            weight=-1.5e-5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # --- 関節初期角のランダム化: オフセット加算 ±30° (2026-09-13, ユーザー指示) ---
        # 既定の reset_joints_by_scale は rough_env_cfg で (1.0, 1.0) に無効化されている上、
        # スケール方式はデフォルト角 0 の関節 (roll/yaw 系) に効かない。オフセット加算方式
        # に置き換え、全関節に ±30° の一様オフセットを入れる (ソフトリミットにクランプ)。
        self.events.reset_robot_joints.func = mdp.reset_joints_by_offset
        self.events.reset_robot_joints.params["position_range"] = (
            -math.radians(30.0),
            math.radians(30.0),
        )

        # --- 上体の傾き抑制 (仕上げ増量) ---
        self.rewards.flat_orientation_l2.weight = -30.0

        # --- カリキュラムを学習終了時点の状態に固定 ---
        self.curriculum.lin_vel_command = None
        self.commands.base_velocity.ranges.lin_vel_x = (-2.0, 2.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.9, 0.9)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        self.curriculum.extreme_commands.params["num_steps"] = 0
        self.curriculum.extreme_commands.params["ramp_steps"] = 1
        self.commands.base_velocity.resampling_time_range = (0.8, 8.0)

        self.curriculum.push_robot_stage1 = None
        self.events.push_robot.interval_range_s = (0.5, 8.0)
        self.events.push_robot.params["velocity_range"] = {
            "x": (-0.7, 0.7),
            "y": (-0.7, 0.7),
            "roll": (-0.06, 0.06),
            "pitch": (-0.06, 0.06),
        }


@configclass
class K1FlatStancePlaneWideCfg(K1FlatStancePlanePolishCfg):
    """model_52700 からの速度分布拡張: y ±0.9 → ±1.9 (2026-11-14〜16。x ±2.8 は未着手)。

    参照動作ベースの歩行で同じ実機が x 2.8 / y 1.9 m/s 程度まで出せると判明したため、
    学習分布をそこへ広げる (scripts/rsl_rl/WALK_HANDOFF.md 参照)。

    K1FlatStancePlanePolishCfg との違い:

    * 位相周波数: ノルム依存マッピングは model_52700 のまま。横移動時のみ
      (|vy| - 0.5) × lateral_gain 0.75 Hz を加算 (3 箇所同時)。
    * 速度追従の粗い項 (std 1.0) を追加: 届かない指令で「諦め歩行」に落ちるのを防ぐ。
    * no_fly に横指令ゲート: |vy| > 1.0 の横移動時のみフライト許可 (ユーザー判断)。
    * 指令領域: |vy| > 1.0 では |vx| 上限を絞る (高速の横移動はほぼ純横、x 2.0 / y 1.0 は含む)。
    * 速度範囲 x ±2.0 / y ±1.9 (単段)、extreme corner 即時有効。
    * 仕上げ: no_fly 12 / feet_slide -1.5 / ang_vel_xy -0.9 / flat_orientation -50。
    * この既定値 = frozen_policies/best_walk/model_56444.pt の最終段の学習設定。

    追加学習は best_walk を logs/rsl_rl/k1_flat/best_walk/ に置いて warm-start
    (scripts/rsl_rl/probe_wide.sh 参照。--reset_noise_std 0.05 必須)。

    NOTE: lateral_gain を有効にしたポリシーをデプロイするときは C++ 側
    cmd_phase_freq() にも同じ横加算を入れること (k1_constants_isaaclab.hpp)。
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 地形: 人工芝前提 (2026-12-06)。平面 0.9 / 凹凸 10% × 0.5〜2 cm ---
        self.scene.terrain.terrain_generator = PLANE_TURF_TERRAIN_CFG

        # --- 上体揺れ: model_52700 の finetune 値 (-0.65 / -40) から、範囲拡張で増えた揺れを
        # 戻すために一段強める (2026-11-16 S2b: +300it で傾きは基準並み、前進 2.0 の
        # roll/pitch 角速度 0.48 → 0.42 rad/s、速度は維持) ---
        self.rewards.ang_vel_xy_l2.weight = -0.9
        self.rewards.flat_orientation_l2.weight = -50.0
        self.rewards.base_ang_acc_l2.weight = -2.0e-5

        # --- フライト/滑りの仕上げ (2026-11-16 P4): 片方だけ強めると他方が増えるので同時に上げる。
        # 前進 2.0 の fly% 2.0 → 1.2 (基準 1.4)、滑りも 1 割減、速度はほぼ維持 ---
        self.rewards.no_fly.weight = 12.0
        self.rewards.feet_slide.weight = -1.5
        # 横に足を開けるよう股関節ロールの偏差罰を緩める (横速度は開き幅 × ケイデンス)
        self.rewards.joint_deviation_hip.weight = -0.02

        # --- 位相周波数: ノルム依存マッピングは best_walk のまま、横移動時のみ加算 (3 箇所同時) ---
        # プローブ (2026-11-15): 高速側アンカーの引き上げ (2.8 Hz@2.0 / 3.0 Hz@2.8) は
        # 再適応中に 2.0 m/s の追従ごと失ったため見送り。横は「開き幅 × ケイデンス」で
        # 頭打ちになるので、|vy| > lateral_low の超過分 × lateral_gain [Hz/(m/s)] を加算する。
        # 採用値 0.75: 純横 1.9 m/s で ~3.1 Hz (実機上限 ~3 Hz、2026-11-15 ユーザー情報)。
        # 2.0 (4.8 Hz) は速いが非現実的、0.5 (2.7 Hz) は横 1.9 → 1.44 m/s 止まり。
        # 前進側の加算 (2026-12-06): 横加算が指令の |vy| だけを見て歩行全体のクロックを
        # 上げるため、斜め指令 (2.0, 1.0) の合成速度 1.89 > 純前進 1.80 となり、経路追従の
        # 上位方策がカニ歩きを選ぶ搾取が起きた (grid_R9.out で確認)。前進にも同形の加算を
        # 与え、合成は compute_cmd_phase_freq 内で max(前進, 横) (加算を積むと斜めが再び
        # 最速になるため)。forward_gain はプローブで決める (既定 0.0 = 従来挙動)。
        # NOTE: 有効化したポリシーのデプロイは C++ cmd_phase_freq() も max 合成式に変えること。
        # forward_gain 0.5 採用 (2026-12-08 プローブ: 0.8 はクロック過多で前進 1.84 止まり、
        # 0.5 で 2.0 指令→1.89-1.91。best_walk model_69437 世代の既定)。
        lateral_phase_freq = {
            "lateral_low": 0.5, "lateral_gain": 0.75,
            "forward_low": 1.5, "forward_gain": 0.5,
        }
        self.observations.policy.gait_phase.params.update(lateral_phase_freq)
        self.observations.critic.gait_phase.params.update(lateral_phase_freq)
        self.rewards.feet_phase.params.update(lateral_phase_freq)
        self.rewards.feet_phase.params["lateral_stance_ratio"] = None  # プローブで override する用

        # --- 速度追従の「さらに粗い」項 (std 1.0) ---
        # プローブ (2026-11-15): 物理上限 (~1.95 m/s) を超える指令を学習分布に入れると、
        # 誤差 >0.3 m/s で既存 2 項 (std 0.25/0.5) が飽和して「全力で走る」旨味が消え、
        # 指令 2.2 → 実速度 1.07 の「諦め歩行」に落ちた (範囲 ±2.0 据え置きでは起きない)。
        # 届かない指令でも速い方が得になる勾配を残す。
        self.rewards.track_lin_vel_xy_vcoarse = RewTerm(
            func=mdp.track_lin_vel_xy_yaw_frame_exp,
            weight=2.4,
            params={"command_name": "base_velocity", "std": 1.0},
        )

        # --- 横移動時のフライト許可 (2026-11-15 ユーザー判断) ---
        # フライト禁止下の横速度は「足の開き幅 ~0.42 m × ケイデンス」で決まり、
        # 基準ポリシーは ~0.86 m/s で頭打ち (実測)。横指令 |vy| 1.0→1.3 で no_fly を 0 へ減衰。
        # 前進側はフライトさせたくない + 「x 2.0 / y 1.0」の斜めは必須 (同日ユーザー要件) なので、
        # |vy| <= 1.0 は no_fly を全量かける。
        self.rewards.no_fly.params.update(
            {"command_name": "base_velocity", "lateral_gate_low": 1.0, "lateral_gate_high": 1.3,
             "forward_gate_low": None, "forward_gate_high": 2.4}
        )

        # --- 振り出し足の高さ: R9 の -150/0.15 は凹凸 30% のつまずき対策で、平坦な人工芝
        # 前提では過剰 (足上げ 6.9 cm・パワー +12%・横/斜めの立ち上がり +0.3〜0.4 s の
        # コスト、2026-12-06 ユーザー判断)。すり足 (芝のパイルに引っかかる) だけ防ぐ
        # 弱い床に緩める。従来の自然な足上げは 5.4 cm ---
        self.rewards.feet_swing_clearance = RewTerm(
            func=feet_swing_clearance,
            weight=-20.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot_link"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot_link"),
                "target_height": 0.07,
            },
        )

        # --- 摩擦 DR: U(min, max) を床 (env) ごとに 1 つ引く。
        # log_uniform=True で低摩擦を厚くできるが速い指令を諦めたので不採用 (WALK_HANDOFF.md L 節)。
        # 上限 3.0 (R9, model_64440) は広すぎて方策が劣化した感触 (2026-12-06 ユーザー判断)
        # → 2.0 に縮小。これ以降の学習は R9 と分布が異なる点に注意 ---
        self.events.physics_material.func = randomize_floor_friction
        self.events.physics_material.params.update(
            {"static_friction_range": (0.3, 2.0), "dynamic_friction_range": (0.3, 2.0),
             "per_env": True, "log_uniform": False}
        )

        # --- 指令領域: 高速の横移動はほぼ純横 (キーパーのセーブ用途、同日ユーザー要件) ---
        # |vy| <= 1.0 は x 全域 (x 2.0 / y 1.0 の斜めを含む)、それより外は |vx| 上限を
        # |vy| = ymax で 0.3 m/s まで線形に絞る。extreme corner も (xmax, 1.0) に置かれる。
        self.commands.base_velocity.lateral_x_knee = 1.0
        self.commands.base_velocity.lateral_x_min = 0.3

        # --- 速度範囲: x ±2.0 据え置き / y ±1.9 (単段。warm-start では EMA 関門が機能しないため
        # 段階拡張はプローブを手で刻んだ: ±1.2 → ±1.5 → ±1.9)。x ±2.8 への拡張は未着手 ---
        self.curriculum.lin_vel_command = K1FlatCurriculumCfg().lin_vel_command
        self.curriculum.lin_vel_command.params["stages_x"] = [(-2.0, 2.0)]
        self.curriculum.lin_vel_command.params["stages_y"] = [(-1.9, 1.9)]
        self.curriculum.lin_vel_command.params["error_threshold"] = [1.0]  # 単段なのでログ表示専用

        # --- extreme corner: 即時有効 (角は (xmax, lateral_x_knee) に置かれる) ---
        self.curriculum.extreme_commands.params["num_steps"] = 0
        self.curriculum.extreme_commands.params["ramp_steps"] = 1
        self.commands.base_velocity.resampling_time_range = (1.0, 7.0)


@configclass
class K1FlatStancePlaneTallCfg(K1FlatStancePlaneWideCfg):
    """重心高さの実験 (2026-12-06, ユーザー案): デフォルト姿勢の膝を伸ばして重心を上げる。

    現行デフォルト姿勢は Hip_Pitch -0.26 / Knee 0.52 / Ankle_Pitch -0.26 (膝 29.8° の
    クラウチ)。これを 70% (Knee 0.36 / Hip・Ankle -0.18) に伸ばす。hip = ankle = -knee/2
    を保つので足裏は水平のまま。幾何的な高さ増は +1 cm 弱と小さいが、狙いは
    (1) 膝の静的保持トルク減 (モーメント腕 ∝ sin(knee/2) で約 -30%) によるパワー低下、
    (2) 実効脚長増による歩幅・速度の伸び。

    **中止条件 (ユーザー指示)**: この歩行 (特に横歩き) はキーパーのセーブ方策にも使うため、
    横移動の安定性 (y 1.9 の転倒率・立ち上がり・tilt) を大きく損なうなら不採用。

    NOTE (デプロイ契約): デフォルト関節角は C++ 側にも焼き込まれており、action は
    デフォルト角からのオフセット・obs の joint_pos も相対値。採用時は C++ の
    デフォルト姿勢配列も同時に変えること (変え忘れてもロードは通るが挙動が壊れる)。
    """

    def __post_init__(self):
        super().__post_init__()

        # 共有の K1_LOCOMOTION_CFG.init_state を変異させないよう、新しいオブジェクトで差し替える
        self.scene.robot.init_state = ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.61),
            joint_pos={
                ".*_Hip_Pitch": -0.18,
                ".*_Hip_Roll": 0.0,
                ".*_Hip_Yaw": 0.0,
                ".*_Knee_Pitch": 0.36,
                ".*_Ankle_Pitch": -0.18,
                ".*_Ankle_Roll": 0.0,
            },
            joint_vel={".*": 0.0},
        )

        # 立位高さが +1 cm 弱上がるので、base 高さの床も合わせて持ち上げる
        self.rewards.base_height_penalty.params["min_height"] = 0.54
        self.rewards.base_height_penalty.params["min_height_high"] = 0.49


@configclass
class K1FlatTurnCfg(K1FlatStancePlaneCfg):
    """高速その場回転タスク (2026-09-12)。コマンド = 目標ヘディングまでの残り角 Δψ。

    `K1FlatStancePlaneCfg` (平面 0.7・摩擦 0.6-1.0・stance_ratio 0.60・no_fly) の
    土台をそのまま使い、**コマンドの意味だけを速度指令から残り角に差し替える**。
    最重視するのは「なるべく早く」「なるべく正確に」目標角へ到達すること。

    観測 (歩行コマンド枠以外) はベースタスクと完全に同一:
    1 ステップ 49 次元というレイアウトは ``history_layout.py`` / ``mdp/symmetry.py`` /
    ``agents/history_policy_exporter.py`` / C++ デプロイ側に共有ハードコードされているため、
    ``velocity_commands`` の 3 次元枠の「中身」だけを ``[0, 0, Δψ/π]`` に差し替える。
    この符号化なら symmetry の ``vel_cmd`` 符号 ``(+1, -1, -1)`` が
    「左右反転で Δψ → -Δψ」とそのまま一致するので、symmetry / history_layout /
    exporter は 1 行も変更不要 (詳細は ``TargetHeadingCommand`` の docstring)。

    K1FlatStancePlaneCfg との主な違い:

    * コマンド: ``ExtremeVelocityCommandCfg`` → ``TargetHeadingCommandCfg``。
    * 速度追従報酬 3 種を削除し、ヘディング追従 (粗 + 鋭) と progress shaping に置換。
    * ``feet_phase`` を削除: 固定ケイデンス 1.8 Hz の接地スケジュールは「急停止時の
      踏み替え強制」になり、最速到達・高精度停止と直接競合する。観測側の
      ``gait_phase`` は 49 次元維持のため残す (固定周波数の自由クロックになる)。
    * 旋回と競合するペナルティを緩和: ``feet_slide`` → デッドバンド版 (支持脚ピボットで
      足中心が ~0.3 m/s 並進するため)、``joint_deviation_hip_yaw`` -1.0 → -0.05
      (Hip_Yaw はその場回転の主動力)。
    * 「その場」の担保として並進速度・並進ドリフトのペナルティを追加。
    * 速度系カリキュラムを全停止し、回転量カリキュラム (±45° → ±90° → ±180°) に置換。

    NOTE (デプロイ側の契約): ONNX の入出力形状は歩行ポリシーと不変だが、
    **コマンド 3 枠に書き込む値の意味が変わる**。C++ 側は ``(vx, vy, ωz)`` ではなく
    ``[0, 0, Δψ/π]`` を毎制御周期書き込むこと。

    使い方 (スクラッチ学習)::

        torchrun --standalone --nproc_per_node=2 train.py \\
            --task Isaac-Velocity-Flat-Turn --headless --distributed --num_envs 2048
    """

    def __post_init__(self):
        super().__post_init__()

        # ------------------------------------------------------------------
        # コマンド: 速度指令 → 目標までの残り角
        # ------------------------------------------------------------------
        # 項名は "base_velocity" のまま据え置く。全報酬・観測が
        # command_name="base_velocity" を参照しているため、名前を変えずに中身だけ
        # 差し替えるのが最小差分になる。
        prev = self.commands.base_velocity
        self.commands.base_velocity = TargetHeadingCommandCfg(
            asset_name=prev.asset_name,
            # 1 回の回転に与える時間 (2026-09-13 に (3.0, 5.0) から短縮)。
            #
            # 実機の運用は「この方策で向きを変える → 直後に歩行ポリシーへ切り替えて
            # 歩き出す」なので、目標角で長く立ち続ける能力には価値がない。
            # 実測 settle_time は 0.40-0.47 s なので (3.0, 5.0) では時間の約 9 割が
            # 「到達済みで静止」に費やされ、肝心の旋回動作の試行回数が稼げていなかった。
            # 平均 4.0 s → 2.0 s で旋回の学習密度が約 2 倍になる。
            #
            # 下限 1.0 s は最大角 (±180°) の settle (<1 s) をぎりぎり許容する値。
            # たまに到達前に再サンプルされるが、それは「旋回中に目標が変わる」状況の
            # 学習になるので害はない。
            # NOTE: 間隔短縮は turn_angle_curriculum が見る「全 env 平均 |Δψ|」を押し上げる
            #       (再サンプル直後の大きい誤差を含む env の比率が上がるため)。
            #       概算では stage0 で ~0.08、stage1 で ~0.13 と閾値 [0.20, 0.35] に対して
            #       十分な余裕があるので、ステージ進行は阻害されない見込み。
            resampling_time_range=(1.0, 3.0),
            rel_standing_envs=0.0,
            heading_command=False,
            debug_vis=True,
            # 下限 0.3 → 0.0 (2026-09-14)。0.3 rad = 17.2° なので、**17° 未満の指令が
            # 学習分布に一度も出ていなかった**。sim2sim で 0-50° が「角度は出るが静止できず
            # 後ろに倒れる」となったのは、この帯域の一部が分布外だったため。
            # 0 付近は「その場に留まれ」という指令になり、静止練習も兼ねる。
            turn_angle_range=(0.0, math.pi),
            success_threshold=math.radians(5.0),
            # 到達後に必ず 2 秒は「目標角でその場静止」させる (2026-09-13)。
            #
            # MuJoCo 検証で、歩行ポリシーへの引き渡し自体は成立するものの、回転終了後に
            # 安定させる動作の学習が不足していることが判明した。原因は上の間隔短縮
            # ((3.0, 5.0) → (1.0, 3.0)) で静止練習の時間を削りすぎたこと。
            #
            # 間隔を戻すのではなくこちらで対処するのは、間隔が到達タイミングと無関係に
            # 引かれるため「回転終了後 N 秒」を保証できないため。初到達を検出してから
            # 2 秒を確保する方が、旋回の学習密度 (settle 0.43→0.34s に効いた) を
            # 保ったまま静止練習だけを足せる。
            # 1 サイクルは 旋回 ~0.35 s + 保持 >=2.0 s ≒ 2.4 s となり、
            # 20 s エピソードあたり約 8 回の旋回を維持できる。
            hold_after_settle_s=2.0,
            # ranges は _resample_command を完全に置き換えたため未使用 (MISSING 回避のダミー)
            ranges=TargetHeadingCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-1.0, 1.0),
                heading=None,
            ),
        )

        # ------------------------------------------------------------------
        # 報酬: 速度追従 → ヘディング追従
        # ------------------------------------------------------------------
        # コマンドの意味が変わったので、速度追従 3 種は「誤った目標」を追うことになる。
        # 必ず全て削除する。
        self.rewards.track_lin_vel_xy_exp = None
        self.rewards.track_lin_vel_xy_coarse = None
        self.rewards.track_ang_vel_z_exp = None

        # 既存の「鋭い項 + 粗い項」構成 (flat_env_cfg.py:416-428 のコメント参照) を踏襲する。
        # 粗い項が遠方 (Δψ ~ π) でも勾配を供給し、鋭い項が最終的な停止精度を出す。
        # exp カーネルは毎ステップ積算されるので「早く着くほど総報酬が大きい」= 「なるべく早く」が
        # 自動的に符号化される (別途の時間ペナルティは不要)。
        # 合計 weight は旧速度追従 (1.5 + 2.4 + 4.8 = 8.7) と同オーダに合わせてある。
        self.rewards.track_heading_coarse = RewTerm(
            func=track_heading_exp,
            weight=3.0,
            params={"command_name": "base_velocity", "std": 1.0},
        )
        self.rewards.track_heading_sharp = RewTerm(
            func=track_heading_exp,
            weight=5.0,
            params={"command_name": "base_velocity", "std": 0.15},
        )
        # スクラッチ学習の立ち上げ用 shaping: 「角度を詰めた速さ」を直接報酬する。
        self.rewards.heading_progress = RewTerm(
            func=heading_progress,
            weight=2.0,
            params={"command_name": "base_velocity", "max_rate": 3.0},
        )

        # ------------------------------------------------------------------
        # 位相報酬の削除 (観測の gait_phase は 49 次元維持のため残す)
        # ------------------------------------------------------------------
        self.rewards.feet_phase = None
        # ||cmd_xy|| が恒等的に 0 なので compute_cmd_phase_freq は常に low_freq を返す。
        # low == high にして「速度依存の傾き」を明示的に殺し、固定 1.8 Hz のクロックにする。
        for group in (self.observations.policy, self.observations.critic):
            group.gait_phase.params.update({"low_freq": 1.8, "high_freq": 1.8})

        # feet_air_time は本家実装が ||cmd[:, :2]|| > 0.1 でゲートするため、本タスクでは
        # 恒等的に 0 になる。残り角ゲート版に差し替えて「回転中は片足支持を報酬、
        # 目標到達後は足踏みを報酬しない」形にする (すり足対策)。
        self.rewards.feet_air_time = None
        # weight 0.2 → 1.0 (2026-09-14)。sim2sim で 130-180° の大角度がほぼ失敗し、
        # 「足踏みして回りすぎる」「足を開いたところで固まる」の 2 パターンが出た。
        # どちらも「滑れないので踏み替えに切り替えようとして失敗する」で説明でき、
        # 実測でも片足支持時間はほぼ 0 (0.0008) のままだった。
        # 滑りを罰する代わりに**代替手段である踏み替えを積極的に報酬**して、
        # 高摩擦下での大角度旋回に使える歩容を獲得させる。
        self.rewards.feet_air_time_heading = RewTerm(
            func=feet_air_time_heading,
            weight=1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot_link"),
                "threshold": 0.4,
                "command_name": "base_velocity",
                "error_threshold": math.radians(5.0),
            },
        )

        # ------------------------------------------------------------------
        # 旋回と直接競合するペナルティの調整
        # ------------------------------------------------------------------
        # 支持脚のピボットでは足中心が ~0.3 m/s で並進する (足を 0.1 m 外に置いて 3 rad/s)。
        # 素の feet_slide はこれを丸ごと罰してしまうので、デッドバンド版に差し替えて
        # 「本当の滑り」だけを罰する。
        self.rewards.feet_slide = None
        self.rewards.feet_slide_deadband = RewTerm(
            func=feet_slide_deadband,
            weight=-0.5,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot_link"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot_link"),
                "v_thresh": 0.25,
            },
        )
        # Hip_Yaw はその場回転の主動力。ガニ股対策の -1.0 (flat_env_cfg.py:499) は
        # 本タスクではタスクそのものを罰するので、ほぼ無効化する。
        self.rewards.joint_deviation_hip_yaw.weight = -0.05

        # ------------------------------------------------------------------
        # 「その場」の担保
        # ------------------------------------------------------------------
        self.rewards.base_lin_vel_xy = RewTerm(
            func=base_lin_vel_xy_l2,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        # 到達後の静止 (2026-09-13)。
        # 上の base_lin_vel_xy (二乗ペナルティ) は低速域で勾配が消えるうえ、到達中の
        # 報酬収支でも全体の 0.5% しかなく (v=0.2 で -0.04 vs track_heading 計 +8.0)、
        # warm-start run では settled_speed が 0.17-0.22 m/s で 570 iter 停滞していた。
        # 到達中のみゲートした exp カーネルで 0-0.3 m/s の帯域に強い勾配を与える。
        # weight は track_heading_sharp (5.0) と同オーダにしないと効かない。
        self.rewards.settle_stillness = RewTerm(
            func=settle_stillness,
            weight=3.0,
            params={
                "command_name": "base_velocity",
                "std": 0.12,
                "error_threshold": math.radians(5.0),
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
        # 到達後の上体の揺れ (**yaw 方向の振動**) の抑制 (2026-09-14, MuJoCo 検証)。
        #
        # 「回転して停止した後、目標角のまわりで首を振り続ける」挙動が出ていた。
        # 自己位置推定・認識に悪影響があるため**必ず消す必要がある** (ユーザー要件)。
        #
        # 既存項では止まらない理由:
        #   * ang_vel_xy_l2 は **roll/pitch しか見ておらず yaw は対象外**
        #   * 加えて二乗ペナルティなので低振幅域で勾配が消える
        #     (±5° @1Hz でも時間平均 -0.075/step = 総報酬の 0.7% 相当)
        #
        # track_heading_exp が「位置」(残り角) を、本項が「速度」(yaw レート) を抑えるので
        # 両者は微分項の関係にあり、リミットサイクル的な振動を止めるのに効く。
        #
        # exp (勾配を作る) と L1 (上限を作らない) の二段構え:
        #   exp 報酬だけだと利得が weight で頭打ちになり、揺れることで
        #   track_heading_sharp (最大 +5.0) の微調整が効くなら競り負けうる。
        #   L1 は振幅に比例して際限なく増えるので、大きな揺れは必ず純損になる。
        self.rewards.settle_ang_stillness = RewTerm(
            func=settle_ang_stillness,
            weight=3.0,
            params={
                "command_name": "base_velocity",
                "std": 0.15,
                "error_threshold": math.radians(5.0),
                "axis_ids": (2,),  # yaw のみ
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
        self.rewards.settle_ang_vel_l1 = RewTerm(
            func=settle_ang_vel_l1,
            weight=-1.5,
            params={
                "command_name": "base_velocity",
                "error_threshold": math.radians(5.0),
                # 制御の微小な揺らぎまで罰すると硬直するので少しだけ許す。
                "deadband": 0.05,
                "axis_ids": (2,),  # yaw のみ
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
        # 速度ペナルティだけだと、ゆっくりした一方向のドリフトが積み上がる。
        # コマンド発行時の位置からの変位を直接罰する。
        self.rewards.base_xy_drift = RewTerm(
            func=base_xy_drift_l2,
            weight=-2.0,
            params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
        )

        # ------------------------------------------------------------------
        # 速度ゲート付きペナルティを素の値に戻す
        # ------------------------------------------------------------------
        # ||cmd_xy|| = 0 なので Stance-Plane の高速域ゲート (1.5→1.8 m/s) は永久に
        # 発火しない。誤解を招くので明示的に素の設定へ戻す。
        self.rewards.base_height_penalty.params.update({
            "min_height": 0.53,
            "min_height_high": None,
        })
        self.rewards.feet_parallel_to_ground.params.update({"gate_high_scale": 1.0})

        # ------------------------------------------------------------------
        # カリキュラム: 速度系を全停止し、回転量カリキュラムに置換
        # ------------------------------------------------------------------
        # lin_vel_command は __init__ 内で ranges.lin_vel_x/y を書き換える
        # (curriculums.py:248 の _apply_stage(0)) ので、必ず None にする。
        self.curriculum.lin_vel_command = None
        # extreme_commands は ExtremeVelocityCommand 専用 (cfg.extreme_prob を書く)。
        self.curriculum.extreme_commands = None
        self.curriculum.turn_angle = CurrTerm(
            func=turn_angle_curriculum,
            params={
                "command_name": "base_velocity",
                # |Δψ_0| の範囲 [rad]。下限は「ほぼ 0 の目標」を避けるため 0.3 で固定し、
                # 上限だけを ±45° → ±90° → ±180° と拡げる。
                "stages": [(0.0, math.pi / 4), (0.0, math.pi / 2), (0.0, math.pi)],
                # 監視するのは全 env 平均の残り角 [rad]。再サンプリング直後の env も
                # 含まれるので完璧でも 0 にはならない。実測に合わせて要調整
                # (最終ステージの値は遷移判定に使われずログ表示専用)。
                "error_threshold": [0.20, 0.35, 0.50],
                "ema_alpha": 0.026,
                "min_updates": 50,
                "stage_cooldown_resamples": 1.5,
                "post_switch_hold_steps": 500,
                "post_switch_ema_scale": 2.0,
            },
        )

        # ------------------------------------------------------------------
        # 接触ダイナミクスの DR 拡大 (2026-09-13)
        # ------------------------------------------------------------------
        # 初回スクラッチ run (2026-09-12_23-07-01) は it550 で収束したが
        # (成功率 0.976 / settle 0.40s / 転倒 2.9%)、``feet_air_time_heading`` が
        # 0.0005 = 片足支持時間ほぼ 0 で、**両足接地のまま足裏を捻る/滑らせる
        # ピボット旋回**を獲得していた。
        #
        # この戦略自体は人型の正当な旋回方法なので罰さない (ユーザー方針)。
        # 代わりに接触ダイナミクスの分布を広げて、捻り滑りのまま sim2real で
        # 成立するようにする。罰する路線 (feet_slide_deadband 増量) は獲得済みの
        # 戦略を壊すだけなので採らない。
        #
        # 副次効果として狙っているのは「高摩擦では足裏が滑れないので、大角度は
        # 踏み替えないと回れない」こと。μ 上限を 1.4 まで入れることで、罰する
        # ことなく踏み替えもレパートリーに入る (= 摩擦に応じて戦略を切り替える
        # 方策になる) ことを期待している。
        #
        # NOTE: 地形マテリアルは friction 1.0 × multiply 結合なので、ここで
        #       ランダム化するロボット側の値がそのまま実効摩擦になる
        #       (K1FlatEnvCfg.__post_init__ のコメント参照)。
        #       make_consistent=True は K1FlatEnvCfg で設定済みのため dynamic <= static が保証される。

        # 摩擦 DR: (0.25, 1.4) → (0.7, 1.5) に引き上げ (2026-09-14, MuJoCo sim2sim 検証後)。
        #
        # MuJoCo (K1_22dof.xml) の実効接触摩擦は **μ = 1.0**。地面 geom は
        # friction="0.4 ..." だが、足の接触 geom (box) に friction 属性が無く MuJoCo の
        # デフォルト (1, 0.005, 0.0001) が使われ、MuJoCo は接触摩擦を 2 geom の
        # 要素ごと最大値で決めるため max(0.4, 1.0) = 1.0 になる。
        #
        # 旧 DR U(0.25, 1.4) は平均 0.825 で、**学習サンプルの 65% が μ<1.0**。
        # つまり学習時間の大半を MuJoCo/実機より滑りやすい床で過ごしており、
        # 足裏が滑る前提のピボット旋回に最適化されていた。sim2sim で
        # 130-180° がほぼ失敗したのはこのため (滑れず、代替の踏み替えも未学習)。
        #
        # 上限は 2.8 まで広げる (RMA 論文が最大 4.5 の摩擦 DR を使っている前例に倣う)。
        # 高摩擦側を厚くすることで「足裏が滑らない」状況が学習に十分含まれ、
        # 大角度旋回では踏み替えの獲得が物理的に強制される。
        # 下限は 0.3。μ は並進の滑りだけでなく、**スピン抵抗 τ = μ·N·r の DR 幅も
        # 一手に引き受けている** (r は USD に焼き込まれ per-env 変更できないため)。
        # 実機データが無い以上、r は物理的な当たり (0.051) を置いて、不確かさは
        # μ の幅でカバーする方針。
        #
        #   学習でカバーされる τ (N=125 と仮定): r=0.051, μ=U(0.3, 3.5) -> 1.9 - 22.3 Nm
        #   実機で想定される τ (床 μ~0.6-1.0、実効半径 0.05-0.097): 3.8 - 12.1 Nm
        #   -> 実機想定は学習範囲の 9% - 50% に位置し、両側に余裕がある。
        #
        # 下限 0.3 は「滑りやすい床でも回りすぎない」ための余裕。上限 3.5 は
        # RMA 論文 (最大 4.5) の前例に倣った高摩擦側の余裕 (2026-09-16 に 2.8 から拡大)。
        # τ の上限 22.3 Nm は Hip_Yaw の出力上限 38.3 Nm の 58% なので、
        # 最高摩擦でも回れなくなることはない。
        #
        # NOTE: r を変えたら μ の範囲も必ず見直すこと (τ が連動して動くため)。
        self.events.physics_material.params["static_friction_range"] = (0.3, 3.5)
        self.events.physics_material.params["dynamic_friction_range"] = (0.3, 3.5)

        # --- 足裏のスピン抵抗: 物理側で再現する (2026-09-14) ---
        #
        # 実機・MuJoCo では足裏が地面をスピンする際にトーショナル摩擦が抵抗トルクを
        # 生むが、IsaacLab の通常の設定経路では K1 に適用できなかった:
        #   1. startup イベントで複製後の prim に modify_collision_properties
        #      → 失敗。env は USD インスタンスとして複製されるため編集不可
        #   2. spawn の collision_props に設定
        #      → 失敗。URDF→USD 変換が collisions prim を既にインスタンス化済み
        #   3. converter の make_instanceable=False
        #      → 無効。urdf_converter.py はこのフラグを参照せず instanceable 固定
        #
        # そのため Isaac 内では足裏が実質無抵抗でスピンでき、方策は「接地したまま
        # 捻る」戦略に居座った。摩擦 DR を平均 0.82→1.65 に上げても、踏み替え報酬を
        # 5 倍にしても片足支持時間は 0.0040→0.0037 と不変 (捻りのコストが 0 なので当然)。
        # sim2sim では Isaac 成功率 97.7% の 130-180° が MuJoCo でほとんど失敗していた。
        #
        # 解決策: make_k1_usd_torsional.py で URDF→USD 変換を行い、変換後の
        # configuration/K1_locomotion_physics.usd (ここでは collision prim が
        # インスタンス化されていない) に torsionalPatchRadius を書き込んだ
        # USD を生成して、それを UsdFileCfg で読む。
        #
        # 半径は **0.051 m** = 足裏 0.18 x 0.07 m に一様圧力を仮定したときの
        # 重心からの平均距離 (数値積分値)。τ ≈ μ·N·r の実効レバー長に対応する。
        #
        # **MuJoCo に合わせてはいけない。** 一時 0.097 (MuJoCo の box-plane が角 4 点で
        # 接触することから逆算した値) にしたが、これは誤り。MuJoCo は検証ツールであって
        # 真値ではなく、角 4 点接触は MuJoCo の衝突判定の離散化の都合にすぎない。
        # 実機の足裏は連続面で、実効半径は実際の圧力分布で決まる。代理指標への
        # 過剰適合になるので、物理的に根拠のある値を使い不確かさは DR で吸収する。
        #
        # 誤りの方向としても 0.097 は危険側だった:
        #   学習 r が実機より低い -> 実機で抵抗が想定より大きい -> 回り足りない
        #                            -> Δψ フィードバックで補正可能 (安全)
        #   学習 r が実機より高い -> 実機で抵抗が想定より小さい -> **回りすぎ**
        #                            -> オーバーシュート・不安定 (危険)
        # 0.097 は実機の上限相当 (端荷重時) なので、回りすぎを誘発しやすい。
        #
        # 値の変遷: 0.04 (根拠なしの目分量) -> 0.064 (近似式、検算せず過大) ->
        #           0.097 (MuJoCo 整合、方針として誤り) -> 0.051 (物理的推定値)。
        #
        # NOTE: r は USD に焼き込まれ DR 化できない (インスタンス化により per-env 変更不可)。
        #       スピン抵抗 τ = μ·N·r の不確かさは **μ の DR 幅が一手に引き受ける**。
        #       r を変えたら μ の範囲も必ず見直すこと。
        # NOTE: 実機で動かした結果が出たら、それを基に r を調整すること。
        #       現状は実機データが無いための物理的な当たりをつけた値にすぎない。
        self.scene.robot.spawn = sim_utils.UsdFileCfg(
            usd_path=_K1_TORSIONAL_USD_PATH,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
        )

        # 物理でスピン抵抗が入ったので、報酬による代行 (foot_spin_in_contact) は
        # 既定では使わない。物理だけで踏み替えが出ない場合の補助として weight を
        # 上げて使う余地は残すが、モデル補正の二重掛けになるので既定は 0。
        self.rewards.foot_spin_in_contact = RewTerm(
            func=foot_spin_in_contact,
            weight=0.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot_link"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot_link"),
                "contact_threshold": 1.0,
                "deadband": 0.3,
            },
        )

        # 地形: PLANE_HEAVY (平面 0.7/凹凸 0.3) → NOISY_FLAT (凹凸 0.7/平面 0.3)。
        # 捻り滑りは足裏全面の接触状態に強く依存するので、凹凸を主にして
        # 接触点の分布・接触ダイナミクスの違いに晒す。
        # NOTE: Stance-Plane が平面重視にしたのは「実機デプロイは完全平面のみ」
        #       という運用実態に合わせて最高速度に余力を回すためで、本タスクは
        #       速度上限を追わないので凹凸側に振り直してよい。
        self.scene.terrain.terrain_generator = NOISY_FLAT_TERRAIN_CFG

        # ------------------------------------------------------------------
        # 初期状態の DR 拡大 (2026-09-13)
        # ------------------------------------------------------------------
        # 関節角のランダム化を復活させる。ベース (velocity_env_cfg) は (0.5, 1.5) だが
        # rough_env_cfg.py の __post_init__ が (1.0, 1.0) で潰しており、毎エピソード
        # 必ず同一の公称姿勢から始まっていた。実機では歩行中の任意の脚配置で
        # 回転指令が飛んでくるので、初期姿勢そのものの分布も広げる。
        #
        # 倍率ベース (reset_joints_by_scale) → オフセットベース (reset_joints_by_offset)
        # に変更する (2026-09-13)。倍率はデフォルト角に掛けるため、**デフォルトが 0 の関節は
        # 何倍しても 0 で全くランダム化されない**。K1 のデフォルト角は
        #   Hip_Pitch -0.26 / Hip_Roll 0.0 / Hip_Yaw 0.0 /
        #   Knee_Pitch 0.52 / Ankle_Pitch -0.26 / Ankle_Roll 0.0
        # なので、倍率 (0.7, 1.3) では 12 関節中 6 関節 (Hip_Roll/Hip_Yaw/Ankle_Roll の左右) が
        # 実効 ±0°、残りも Hip/Ankle_Pitch ±4.5°・Knee ±8.9° にしかなっていなかった。
        # オフセットなら全関節に一律 ±30° がかかる。
        # reset_joints_by_offset は soft_joint_pos_limits (soft_joint_pos_limit_factor=0.9)
        # でクランプするので、関節可動域を超える初期姿勢にはならない。
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-math.radians(30.0), math.radians(30.0)),
                "velocity_range": (0.0, 0.0),
            },
        )

        # リセット時の初期線速度を段階的に広げる (±0.5 → ±1.4 m/s)。
        # 「静止した公称姿勢からしか動作を始められない」方策になるのを防ぐ。
        # 最初から ±1.4 を与えるとスクラッチの「立つ」獲得と competing するので、
        # 300 iter まで据え置き → 1700 iter かけてランプし、**2000 iter で最大**になる
        # (ベースライン run の収束が ~550 iter なので、立てるようになった直後から
        #  ゆっくり広がり、収束後に十分な時間をかけて最大レンジへ到達する)。
        # 対象は水平の x/y のみ。z を含めると reset 時に鉛直射出/叩きつけになる。
        # z / roll / pitch / yaw は cfg の値 (±0.5) のまま。
        self.curriculum.reset_base_velocity = CurrTerm(
            func=reset_base_velocity_curriculum,
            params={
                "term_name": "reset_base",
                "start_speed": 0.5,
                "end_speed": 1.4,
                "num_steps": 300,
                "ramp_steps": 1700,
                "axes": ("x", "y"),
            },
        )


@configclass
class K1FlatTurnFinetuneCfg(K1FlatTurnCfg):
    """学習済み回転ポリシーからの warm-start (追加学習) 用 (2026-09-13)。

    `K1FlatTurnCfg` で学習した方策 (例: 2026-09-13_04-31-39/model_4200.pt,
    settle 0.344 s / success 0.981 / 転倒 0.027) に対して、
    後から足した要件を追加学習させるための設定。スクラッチで撒き直すより速い。

    追加要件 (どちらも K1FlatTurnCfg 側に実装済みで、本クラスは継承するだけ):

    * ``hold_after_settle_s=2.0``: 到達後 2 秒の静止保持。MuJoCo 検証で
      「歩行への引き渡しは成立するが、回転終了後に安定させる動作の学習が不足」
      と判明したため。
    * 初期関節角 ±30° のオフセットランダム化。

    **本クラスの役割はカリキュラムを最終状態に固定することだけ。**
    ``--resume`` では ``common_step_counter`` が 0 に戻るため、何もしないと
    カリキュラムが最初から再進行し、±180°・±1.4 m/s を習得済みの方策が
    ±45°・±0.5 m/s に引き戻されて能力を削ってしまう。
    (``K1FlatStancePlanePolishCfg`` が lin_vel 側で同じ回避をしている)

    NOTE: ``turn_angle_curriculum`` / ``reset_base_velocity_curriculum`` は
    ``__init__`` や毎回の呼び出しで cfg を上書きするので、``None`` にするだけでなく
    対応する cfg 値を明示的に書き戻す必要がある。

    使い方 (LR 張り付き対策として --reset_noise_std を必ず付ける。
    train.py はこの引数があるとオプティマイザ状態の読み込みもスキップする)::

        torchrun --standalone --nproc_per_node=2 train.py \\
            --task Isaac-Velocity-Flat-Turn-Finetune --headless --distributed \\
            --num_envs 2048 --resume --load_run 2026-09-13_04-31-39 \\
            --checkpoint model_4200.pt --reset_noise_std 0.05 --max_iterations 2000
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 目標角レンジを最終段 (±180°) に固定 ---
        self.curriculum.turn_angle = None
        self.commands.base_velocity.turn_angle_range = (0.0, math.pi)

        # --- 初期線速度を最終値 (±1.4 m/s) に固定 ---
        # z / roll / pitch / yaw は K1FlatTurnCfg が継承している ±0.5 のまま。
        self.curriculum.reset_base_velocity = None
        self.events.reset_base.params["velocity_range"] = {
            "x": (-1.4, 1.4),
            "y": (-1.4, 1.4),
            "z": (-0.5, 0.5),
            "roll": (-0.5, 0.5),
            "pitch": (-0.5, 0.5),
            "yaw": (-0.5, 0.5),
        }


@configclass
class K1FlatGoalkeeperFastCfg(K1FlatGoalkeeperCfg):
    """ゴールキーパーの高速実験版: y ±1.8 m/s + 最大ケイデンス 2.5 Hz (2026-08-18)。

    通常版 FlatEnv では ±1.8 m/s は「2.0 Hz ケイデンスでは脚長的に位相通りに届かず
    崩れた歩容になる」ため ±1.5 にキャップした経緯がある (rough_env_cfg 参照)。
    本設定はケイデンス上限を 2.5 Hz に引き上げることで、歩幅ではなく歩数で
    ±1.8 m/s の横移動に届くかを試す。

    K1FlatGoalkeeperCfg との違い:

    * 位相周波数マッピング: 高速側を 2.0 → 2.5 Hz に引き上げ (1.0 m/s 以下 1.8 Hz は
      共通、1.8 m/s で 2.5 Hz、以降も同じ傾きで外挿)。obs (policy/critic) と
      feet_phase 報酬の 3 箇所を同時に上書きし、位相積分の整合を保つ。
    * y カリキュラム: ±1.5 → ±1.8 の 1 段拡張 (±1.5 習得済みポリシーからの
      warm-start 前提)。x は ±0.7 固定のまま。
    * extreme corner: ±1.5 版で頑健化済みの warm-start 前提で 3000 iter から導入。

    NOTE: デプロイ時は C++ 側 cmd_phase_freq() の高速側周波数も 2.5 Hz に
    合わせること (k1_constants_isaaclab.hpp)。
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 位相周波数マッピング: 高速側 2.5 Hz ---
        # 位相アキュムレータは obs/reward のどちらが先に呼ばれても同じ周波数で
        # 積分されるよう、params を持つ全 3 項を同じ値で上書きする。
        gk_phase_freq = {
            "low_speed": 1.0,
            "high_speed": 1.8,
            "low_freq": 1.8,
            "high_freq": 2.5,
        }
        self.observations.policy.gait_phase.params.update(gk_phase_freq)
        self.observations.critic.gait_phase.params.update(gk_phase_freq)
        self.rewards.feet_phase.params.update(gk_phase_freq)

        # --- y カリキュラム: ±1.5 開始 → ±1.8 ---
        self.curriculum.lin_vel_command.params["stages_x"] = [
            (-0.7, 0.7),
            (-0.7, 0.7),
        ]
        self.curriculum.lin_vel_command.params["stages_y"] = [
            (-1.5, 1.5),
            (-1.8, 1.8),
        ]
        # stage0 閾値は ±1.5 習得済み実測 (~0.43)。最終値はログ表示専用。
        self.curriculum.lin_vel_command.params["error_threshold"] = [0.43, 0.55]

        # --- extreme corner: warm-start 前提でさらに前倒し ---
        self.curriculum.extreme_commands.params["num_steps"] = 3000
        self.curriculum.extreme_commands.params["ramp_steps"] = 1500


@configclass
class K1FlatEnvLearnStandingCfg(K1FlatEnvCfg):
    """追加学習で立ち姿勢を覚えるための環境設定。これは予め普通のFlatで学習したポリシーに追加学習する用途"""
    def __post_init__(self):
        super().__post_init__()
        # Rewards
        self.commands.base_velocity.resampling_time_range = (1.0, 5.0)  # コマンドのリサンプリング時間の範囲を変更
        self.commands.base_velocity.rel_standing_envs = 0.3

@configclass
class K1FlatImproveSteadynessCfg(K1FlatEnvCfg):
    """学習済のポリシーに対して安定化のための追加学習を行う際の環境設定"""
    def __post_init__(self):
        super().__post_init__()
        # Rewards
        self.commands.base_velocity.resampling_time_range = (1.0, 4.0)  # コマンドのリサンプリング時間の範囲を変更
        self.rewards.ang_vel_xy_l2.weight = -0.30 * 1.7
        self.rewards.lin_vel_z_l2.weight = -0.8
        self.rewards.action_rate_l2.weight = -0.6 * 1.3
        self.rewards.dof_acc_l2.weight = -1.2e-6
        self.rewards.dof_torques_l2.weight = -1.0e-5

@configclass
class K1FlatImproveAngTrackingCfg(K1FlatEnvCfg):
    """学習済ポリシーに対して角速度(yaw)追従を強化するための追加学習用環境設定。

    背景: lin_vel 高速域の追従はカリキュラム+coarse項の追加で改善した一方、
    その過程で track_ang_vel_z_exp の重みが 3.0→2.0 に下げられ lin 偏重になり、
    結果として yaw 追従精度が低下した。本設定は lin の高速追従を維持しつつ
    ang の追従を取り戻すよう、報酬バランスを yaw 側に振り直して再学習する。

    使い方: 既存 Flat ポリシーの checkpoint から --resume で追加学習する。
        ./train_ang_tracking.sh --resume --load_run <既存run名>
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 角速度追従を強化 ---
        # 鋭い項 (std=0.25) の重みを 2.0 → 4.0 に引き上げ、yaw 追従を最優先にする。
        self.rewards.track_ang_vel_z_exp.weight = 4.0
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.25
        # lin 側の coarse 項と同じ思想で ang にも広い std の項を追加する。
        # 鋭い項 (std=0.25) は誤差 ~0.4 rad/s で exp(-err²/std²) が飽和し勾配が消えるため、
        # 旋回コマンドが大きく追従誤差が大きい領域で「もっと回せ」の信号が死ぬ。
        # std を広げた同形の報酬を小重みで加算し、高誤差域でも勾配を残す。
        self.rewards.track_ang_vel_z_coarse = RewTerm(
            func=mdp.track_ang_vel_z_world_exp,
            weight=1.0,
            params={"command_name": "base_velocity", "std": 0.5},
        )

        # --- lin の高速追従を「忘れさせない」ためカリキュラムを凍結 ---
        # checkpoint には curriculum の進捗が保存されないため、resume すると
        # lin_vel_command カリキュラムが stage0 (±0.6) から再進行してしまい、
        # せっかく獲得した高速追従を一時的に練習しなくなる。yaw 追従の再学習に
        # 集中するため、lin の段階的拡張は止めて最終ステージ相当の広い範囲で固定する。
        self.curriculum.lin_vel_command = None
        self.commands.base_velocity.ranges.lin_vel_x = (-1.8, 1.8)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.9, 0.9)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # 多様な yaw コマンドに頻繁に晒すためリサンプリング間隔を短めに固定する。
        self.commands.base_velocity.resampling_time_range = (1.0, 5.0)


@configclass
class K1FlatImprovePostureCfg(K1FlatEnvCfg):
    """学習済ポリシーに対して上体の傾き・上下動を抑える仕上げ学習用の環境設定。

    2 万イテレーションのフルパイプライン学習済みモデルからの resume を前提とする。
    checkpoint にはカリキュラムの進捗が保存されないため、resume 時に 0 から
    再進行しないよう、各カリキュラムを「学習終了時点の状態」に固定する:

    * lin_vel_command: 段階拡張を止め、最終ステージ相当の範囲で固定
    * extreme_commands: 最初から発動 (num_steps=0, ramp_steps=1 で即 α=1 →
      extreme_prob=0.35 + resampling (0.8, 8.0))
    * push_robot: stage1 相当の値を直接設定

    使い方::

        ./train_posture.sh --resume --load_run <既存run名>
    """

    def __post_init__(self):
        super().__post_init__()

        # --- トルク系の抑制 ---
        self.rewards.dof_torques_l2.weight = -1.5e-5

        # --- 機械パワー (torque * joint_vel) の抑制 ---
        # dof_torques_l2 は姿勢を「支えているだけ」の静的な保持トルクも罰するため、
        # 傾き抑制 (flat_orientation_l2) と競合しやすい。パワーは実際に仕事をしている
        # 動き — 高速な振り回しや拮抗筋的な押し合い — だけを罰するので、姿勢保持を
        # 犠牲にせずエネルギー効率と滑らかさを促せる。
        # 絶対値和なので値のスケールは sum|τ·ω| [W] 相当 (数十〜数百 W)。重みは
        # dof_torques_l2 の寄与と同程度の桁になる初期値なので、reward logger で
        # 他項と桁を突き合わせて要チューニング (効かなければ増量、追従が落ちるなら減量)。
        # 重み探索 (2026-08-09, 300it プローブ × {-1e-5, -3e-5, -1e-4, -3e-4}):
        # -1e-4 で err_vel_xy 1.02→1.28 と追従悪化が進行、-3e-4 は歩行放棄で崩壊。
        # -3e-5 は追従 +0.04 (seed ノイズ帯上端)・姿勢維持でパワー約 3 割減となり、
        # 「追従を妨げない範囲の最大」として採用。-1e-5 は無害だが削減効果ほぼ無し。
        self.rewards.joint_power_l2 = RewTerm(
            func=joint_power_l2,
            weight=-3.0e-5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )


        # --- 上体の傾き抑制 ---
        # m04 レシピ (2026-07-28〜29): フルパイプライン学習後の仕上げ resume で
        # -20 → -40 に増量すると傾き -34%、追従・位相・振動は維持。
        # NOTE: m01 (最初から -40 + extreme) はスクラッチ学習では lin 崩壊したが、
        # 本設定は「習得済みポリシーの仕上げ」なので条件が異なる。lin 追従
        # (error_vel_xy) が悪化し続ける場合は -30 程度へ緩めること。
        self.rewards.flat_orientation_l2.weight = -40.0
        self.rewards.ang_vel_xy_l2.weight = -0.85

        # --- feet flat  ---
        # なんかflatのペナルティがデカすぎるので減らす
        self.rewards.feet_parallel_to_ground.weight = 19.0

        # --- termination ---
        # 転倒も減らしたいので、死亡ペナルティを増やす
        self.rewards.termination_penalty.weight = -600.0

        # --- 上体の上下動抑制 ---
        # lin_vel_z_l2 (速度ペナルティ) は歩容の構造的下限で飽和し増量無効 (q系列)。
        # 高さ「位置」の偏差を直接罰して vaulting の振幅自体を縮める。
        # 重みは reward logger で他項 (ang_vel_xy_l2 ≈ 0.01〜0.1/step) と桁を
        # 合わせた初期値。効かなければ増やし、着地が硬くなるなら減らす。
        # self.rewards.base_height_track.weight = -30.0
        # ↑これは正直難しいのでおそらく無しの方が良い。

        # base_height_penalty (minimum_height, min_height=0.53, weight=-100) が
        # 目標高さ 0.53 と干渉する (目標付近で常に -100 が出る) ので閾値を下げる。
        # self.rewards.base_height_penalty.params["min_height"] = 0.48

        # --- カリキュラムを学習終了時点の状態に固定 ---
        # lin_vel_command: 最終ステージ相当で固定 (再進行による "忘れ" を防ぐ)
        self.curriculum.lin_vel_command = None
        self.commands.base_velocity.ranges.lin_vel_x = (-1.5, 1.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.9, 0.9)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # extreme_commands: 最初から発動させる。num_steps=0 で 1 イテレーション目
        # から有効になり、ramp_steps=1 で即座に α=1 (extreme_prob=0.35 +
        # resampling_time_range (0.8, 8.0) 差し替え) に達する。
        self.curriculum.extreme_commands.params["num_steps"] = 0
        self.curriculum.extreme_commands.params["ramp_steps"] = 1
        # α=1 到達前の初回分も含め、リサンプリング間隔は最初から本番値にする
        self.commands.base_velocity.resampling_time_range = (0.8, 8.0)
        self.curriculum.command_resampling_time_range = None

        # push_robot: いきなり厳しい状態にする
        self.curriculum.push_robot_stage1 = None
        self.events.push_robot.interval_range_s = (0.5, 8.0)
        self.events.push_robot.params["velocity_range"] = {
            "x": (-0.7, 0.7),
            "y": (-0.7, 0.7),
            "roll": (-0.06, 0.06),
            "pitch": (-0.06, 0.06),
        }


@configclass
class K1FlatImprovePostureFastCfg(K1FlatImprovePostureCfg):
    """高速歩行版 (K1FlatFastCfg: x ±1.8 + 最大 2.5 Hz) ポリシー用の姿勢仕上げ設定 (2026-08-21)。

    K1FlatImprovePostureCfg は通常版 (x ±1.5 / 2.0 Hz) の学習終了時状態で
    カリキュラムを固定するため、高速版ポリシーに直接使うと位相周波数マッピングが
    学習条件と食い違い (2.0 vs 2.5 Hz)、コマンド範囲も ±1.5 に縮んでしまう。
    本設定は姿勢仕上げの報酬構成 (flat_ori -40 / joint_power -3e-5 等) を
    そのまま使い、位相と範囲だけ K1FlatFastCfg の学習終了時状態に合わせる。

    使い方::

        torchrun --standalone --nproc_per_node=2 train.py \\
            --task Isaac-Velocity-Flat-Posture-Fast --headless --distributed \\
            --num_envs 2048 --resume --load_run <高速版run名> --reset_noise_std 0.05
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 位相周波数マッピング: K1FlatFastCfg と同一 (高速側 2.5 Hz) ---
        fast_phase_freq = {
            "low_speed": 1.0,
            "high_speed": 1.8,
            "low_freq": 1.8,
            "high_freq": 2.5,
        }
        self.observations.policy.gait_phase.params.update(fast_phase_freq)
        self.observations.critic.gait_phase.params.update(fast_phase_freq)
        self.rewards.feet_phase.params.update(fast_phase_freq)

        # --- コマンド範囲: 高速版の学習終了時状態 (x ±1.8) で固定 ---
        self.commands.base_velocity.ranges.lin_vel_x = (-1.8, 1.8)

        # --- joint_power は ±1.8 向けに半減 (2026-08-22) ---
        # パワーは速度の 2 乗で増えるため、±1.5 で調整した -3e-5 は ±1.8 では実効的に
        # 約 2 倍効き、err_vel_xy 1.18→1.83 の漸進崩壊を起こした (300it プローブで
        # 主因を特定: flat_ori -40→-30 は効果なし、jp 半減で悪化がほぼ停止)。
        self.rewards.joint_power_l2.weight = -1.5e-5


@configclass
class K1FlatEnvCfg_PLAY(K1FlatEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 0.1
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


##
# 歩行 ⇄ 回転の遷移学習 (2026-09-14)
##


@configclass
class K1TransitionModeCfg(ObsGroup):
    """補助観測: `TransitionCommand` の現在モード (0=walk / 1=turn, 1 次元, 履歴なし)。

    方策の入力ではない (rsl_rl の obs_groups に含めない)。``MultiExpertPPO`` が
    env ごとに「どの expert がアクションを出すか」を決めるために読む。
    """

    mode = ObsTerm(func=transition_mode, params={"command_name": "base_velocity"})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class K1FlatTransitionObservationsCfg(K1FlatObservationsCfg):
    """K1 Flat の観測 (command + policy/critic 履歴) に補助グループ ``expert_mode`` を足したもの。"""

    expert_mode: K1TransitionModeCfg = K1TransitionModeCfg()


def _gate(term: RewTerm, mode: int) -> RewTerm:
    """既存の報酬項を `mode_gated` で包み、指定モードのときだけ有効にする。"""
    return RewTerm(
        func=mode_gated,
        weight=term.weight,
        params={"mode": mode, "func": term.func, "params": dict(term.params)},
    )


def _reward_terms(rewards_cfg) -> dict[str, RewTerm]:
    """RewardsCfg インスタンスの有効な報酬項を名前→RewTerm で返す。

    ``__post_init__`` で setattr された項も拾うため ``vars()`` を走査する
    (dataclasses.fields では取れない)。None と weight 0.0 の項は「無し」扱い。
    """
    out: dict[str, RewTerm] = {}
    for name, term in vars(rewards_cfg).items():
        if isinstance(term, RewTerm) and term.weight != 0.0:
            out[name] = term
    return out


def _same_reward(a: RewTerm, b: RewTerm) -> bool:
    return a.func is b.func and a.weight == b.weight and a.params == b.params


def merge_expert_rewards(rewards_cfg, walk_rewards, turn_rewards) -> None:
    """歩行 expert と回転 expert の報酬設定を 1 つの RewardsCfg にマージする (in-place)。

    * 両者で完全に同一の項 → そのまま (常時有効)。
    * 片方にしか無い / 中身が異なる項 → それぞれ ``mode_gated`` で自モードのみ有効にする。
      両方に (異なる形で) ある場合、歩行側は元の名前、回転側は ``<name>_turn`` で登録する。

    これにより各 expert は「自分が単体学習で見ていた報酬と厳密に同じもの」を自モードで
    受け取り、回転側 cfg (K1FlatTurnCfg) や歩行側 cfg を変更しても遷移環境が自動で追従する。
    """
    walk = _reward_terms(walk_rewards)
    turn = _reward_terms(turn_rewards)
    # 既存の項を全て消してから組み立て直す (StancePlane 由来の項が残らないように)
    for name in list(vars(rewards_cfg)):
        if isinstance(getattr(rewards_cfg, name), RewTerm) or getattr(rewards_cfg, name) is None:
            setattr(rewards_cfg, name, None)
    for name in sorted(set(walk) | set(turn)):
        w, t = walk.get(name), turn.get(name)
        if w is not None and t is not None and _same_reward(w, t):
            setattr(rewards_cfg, name, w)
        else:
            if w is not None:
                setattr(rewards_cfg, name, _gate(w, MODE_WALK))
            if t is not None:
                setattr(rewards_cfg, name if w is None else f"{name}_turn", _gate(t, MODE_TURN))


@configclass
class K1FlatTransitionCfg(K1FlatStancePlaneCfg):
    """歩行 expert ⇄ 回転 expert の遷移学習環境 (2026-09-14, 2026-09-16 自動同期化)。

    目的: 単体では完成している歩行 expert (`K1FlatStancePlanePolishCfg` 系) と回転 expert
    (`K1FlatTurnCfg`) に、「実行途中で相手から制御を引き継ぐ / 相手へ引き渡す」状況を
    追加学習させる。RPG (Robust Policy Gating) の policy-transition randomization を
    コマンド追従設定に移植したもので、ゲーティング網は使わない (ハード切替)。

    **各 expert の学習設定を参照 cfg から取り込む** (手コピーはしない):

    * 歩行側の参照 = `K1FlatStancePlanePolishCfg` (歩行 expert 51500 系の最終学習設定)、
      回転側の参照 = `K1FlatTurnFinetuneCfg` (カリキュラム最終状態で固定された回転設定)。
    * 報酬は `merge_expert_rewards` で両者をマージ: 同一の項は常時、片方だけ / 異なる項は
      ``mode_gated`` で自モードのみ有効。回転 cfg の報酬を変えればここも自動で変わる。
    * コマンド生成器の cfg (歩行の速度レンジ・extreme、回転の目標角レンジ・到達判定) も
      参照 cfg から deepcopy する。

    構成:

    * コマンド ``base_velocity`` = `TransitionCommandCfg`。env ごとのモードで歩行 / 回転の
      中身を切り替える。モード遷移 (walk 区間長・到達後保持・割り込み) は
      `TransitionCommand` の docstring 参照。
    * 切替の瞬間、観測履歴 (policy / critic) のコマンド枠を全ステップ 0 にする
      (履歴バッファは両 expert で 1 本共有。デプロイ側も同じ処理をすること)。
    * 補助観測グループ ``expert_mode`` を追加 (方策入力ではない)。
    * 物理: ロボット USD は回転側と同じ**足裏トーショナル摩擦入り** (ピボット戦略はスピン
      抵抗の存在が前提。歩行 expert にとっては新しい物理だが、足首 armature 修正と合わせて
      歩行側の遷移学習で吸収させる方針、2026-09-16 ユーザー決定)。地形は PLANE_HEAVY・
      摩擦 DR (0.6, 1.0) = 両 expert の学習分布の共通部分。初期関節 ±30° オフセットは
      両 expert が経験しているので採用。
    * 学習は `MultiExpertPPO` (``Isaac-Velocity-Flat-Transition-Walk`` / ``-Turn``) で行い、
      一方を学習・他方を凍結 checkpoint から実行する。

    NOTE: 歩行 expert を凍結して回転側を先に学習すると、凍結歩行 expert は未適応の物理
    (トーショナル USD + armature 修正) で動く。歩行側を先に学習する方が安全。

    使い方 (歩行 expert を学習、回転 expert を凍結)::

        torchrun --standalone --nproc_per_node=2 train.py \\
            --task Isaac-Velocity-Flat-Transition-Walk --headless --distributed --num_envs 2048 \\
            --resume --checkpoint /abs/path/k1_flat/<run>/model_51500.pt --reset_noise_std 0.05 \\
            --frozen_ckpt turn=/abs/path/k1_turn/<run>/model_XXXX.pt --max_iterations 2000

    回転 expert を学習する場合は ``--task Isaac-Velocity-Flat-Transition-Turn`` と
    ``--frozen_ckpt walk=...`` にする。
    """

    observations: K1FlatTransitionObservationsCfg = K1FlatTransitionObservationsCfg()

    def __post_init__(self):
        super().__post_init__()

        # 参照 cfg (各 expert の最終学習設定)。純粋な Python 設定なので実体化は軽い。
        # 2026-11-16: 歩行 expert が best_walk/model_56444 (横速度拡張) になったので参照も Wide に。
        # 位相周波数の横加算 (lateral_gain) は観測側にも同じ params を入れる (報酬側は
        # merge_expert_rewards が walk_ref から取り込む)。turn 中は cmd_xy = 0 なので影響しない。
        walk_ref = K1FlatStancePlaneWideCfg()
        turn_ref = K1FlatTurnFinetuneCfg()
        self.observations.policy.gait_phase.params.update(walk_ref.observations.policy.gait_phase.params)
        self.observations.critic.gait_phase.params.update(walk_ref.observations.critic.gait_phase.params)

        # ------------------------------------------------------------------
        # カリキュラムを学習終了時点の状態に固定 (両参照 cfg と同じ回避)
        # ------------------------------------------------------------------
        # 複合コマンドの cfg は ExtremeVelocityCommandCfg ではないので、これらの
        # カリキュラム (term.cfg.ranges / extreme_prob を書く) は必ず外す。
        self.curriculum.lin_vel_command = None
        self.curriculum.extreme_commands = None
        self.curriculum.command_resampling_time_range = None
        self.curriculum.push_robot_stage1 = None
        # push は stage1 相当 (両 expert とも経験している範囲) で固定
        self.events.push_robot.interval_range_s = (4.0, 8.0)
        self.events.push_robot.params["velocity_range"] = {
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "roll": (-0.02, 0.02),
            "pitch": (-0.02, 0.02),
        }
        # 初期関節角 ±30° オフセット (歩行 Polish / 回転 とも採用済み)
        self.events.reset_robot_joints = copy.deepcopy(turn_ref.events.reset_robot_joints)

        # ------------------------------------------------------------------
        # 物理: 回転 expert と同じトーショナル摩擦入り USD
        # ------------------------------------------------------------------
        self.scene.robot.spawn = copy.deepcopy(turn_ref.scene.robot.spawn)

        # ------------------------------------------------------------------
        # コマンド: 歩行生成器 (Polish の最終状態) + 回転生成器 (Finetune の最終状態) → 複合
        # ------------------------------------------------------------------
        walk_cfg: ExtremeVelocityCommandCfg = copy.deepcopy(walk_ref.commands.base_velocity)
        # Polish は extreme を「カリキュラム即時 α=1」で入れており cfg 値自体は 0.0 のまま
        # なので、カリキュラム無しの本環境では明示的に最終値を書く。
        walk_cfg.extreme_prob = 0.35
        walk_cfg.extreme_frac = 0.7

        turn_cfg: TargetHeadingCommandCfg = copy.deepcopy(turn_ref.commands.base_velocity)
        turn_cfg.debug_vis = False
        turn_cfg.hold_after_settle_s = 0.0  # 未使用 (turn_hold_range が代替)

        self.commands.base_velocity = TransitionCommandCfg(
            asset_name=walk_cfg.asset_name,
            debug_vis=walk_cfg.debug_vis,
            walk_cfg=walk_cfg,
            turn_cfg=turn_cfg,
            initial_turn_prob=0.3,
            walk_duration_range=(2.0, 6.0),
            turn_hold_range=(0.2, 1.0),
            turn_interrupt_prob=0.15,
            turn_interrupt_time_range=(0.15, 0.8),
            turn_max_duration=4.0,
            zero_command_history_on_switch=True,
        )

        # ------------------------------------------------------------------
        # 報酬: 両 expert の報酬をマージ (同一 → 常時、差分 → 自モードのみ)
        # ------------------------------------------------------------------
        # NOTE: 本家 feet_air_time は ||cmd_xy|| > 0.1 で内部ゲートされ turn モードでは
        #       自動的に 0 になるが、回転側に無い項なので walk ゲートが付く (無害)。
        merge_expert_rewards(self.rewards, walk_ref.rewards, turn_ref.rewards)


@configclass
class K1FlatGatingCfg(K1FlatTransitionCfg):
    """凍結 expert を混合するゲート網の学習用 (2026-09-23)。K1FlatTransitionCfg との差分のみ。

    ゲートの目的は優先順に (1) 転倒しない、(2) 滑らかに遷移する、(3) 後続タスクの性能を保つ。
    (3) は各 expert 自身の報酬 (モードゲート済み) がそのまま担う。(2) は GatingPPO の
    内発報酬 ((Δw)^2 平滑化 + 猶予後のモード整合) と共通の action_rate / dof_acc。
    (1) を最優先にするため転倒の終了ペナルティを 2 倍にする (-200 → -400)。

    両 expert は凍結なので、遷移の練習密度を上げるためにモード切替を Transition より
    頻繁にする (walk 1.5-4 s、到達後保持 0.2-0.8 s、開始時 turn 50%)。
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.termination_penalty.weight = -400.0
        cmd = self.commands.base_velocity
        cmd.initial_turn_prob = 0.5
        cmd.walk_duration_range = (1.5, 4.0)
        cmd.turn_hold_range = (0.2, 0.8)
        # デプロイ側 (rl_policy_isaaclab_node.cpp, 2026-10-29) の「早期打ち切り + 歩行側の
        # ヨー上乗せ」と同じ切替にする。残り 15 度で walk に倒し、残りは ωz = 4.0 * 残り角
        # (±3.0 rad/s, 0.6 s) として歩行コマンドに乗せる。ゲートはこの状態分布
        # (回りながら歩き出す) で遷移を学習することになる。C++ 側の定数を変えたら
        # ここも合わせる。
        # 実機の指令域に合わせる (2026-10-31 ユーザー指示): x は ±2.0 で既に一致、y は
        # best_walk 由来の ±0.9 では足りず実機は 1.2 m/s まで出す。高速域から pivot に入る
        # 遷移の密度も上げる (extreme = |v| が max の 0.7 倍以上を引く確率)。
        # 注意: best_walk 自体は y ±0.9 で学習しているので 1.2 は expert にとって分布外。
        # 横 1.2 の追従が悪い場合はゲートではなく best_walk 側の追加学習が必要。
        # 2026-11-16: best_walk/model_56444 で y ±1.9 が学習分布に入ったので歩行側と同じ領域にする
        # (|vy| > 1.0 では |vx| 上限が絞られる。walk_cfg.lateral_x_knee は Wide から引き継ぐ)。
        cmd.walk_cfg.ranges.lin_vel_y = (-1.9, 1.9)
        cmd.walk_cfg.extreme_prob = 0.6
        cmd.turn_early_exit_rad = 15.0 * math.pi / 180.0
        cmd.yaw_assist_gain = 4.0
        cmd.yaw_assist_max = 3.0
        cmd.yaw_assist_s = 0.6

        # --- 摩擦 DR: 歩行 expert と同じ引き方に揃える (2026-11-20 ユーザー指示) ---
        # 凍結する歩行 expert が U(0.3, 2.0)・床ごとに 1 つ (per_env) で学習しているので、
        # ゲートと回転 expert の追加学習も同じ分布で回す。K1FlatStancePlaneCfg 由来の
        # U(0.6, 1.0)・shape ごとのままだと、低摩擦/高摩擦でのゲートの振る舞いも
        # 「両足とも滑る床」も学習に出てこない (mdp.randomize_floor_friction の docstring 参照)。
        # 2026-12-08: 歩行 expert が model_69437 (人工芝世代) になり上限が 3.0 → 2.0 に
        # 縮小されたので追従する。
        # 地形も歩行 expert と同じ人工芝 (平面 0.9 / 凹凸 10% × 0.5〜2 cm) に揃える (2026-12-09)。
        # 12-08 は「凹凸 30% × 1〜4 cm のままが保守側」として PLANE_HEAVY を据え置いたが誤り:
        # 凍結 expert を分布外に置くだけで、model_69437 は凹凸 30% × μ2.0 の横 1.9 m/s で
        # 15 s に 3.9 % 転ぶ (人工芝なら 0 %、model_64440 は凹凸 30% でも 0 %)。
        # best_gating/README.md「地形の不整合」節。
        self.scene.terrain.terrain_generator = PLANE_TURF_TERRAIN_CFG
        self.events.physics_material.func = randomize_floor_friction
        self.events.physics_material.params.update(
            {
                "static_friction_range": (0.3, 2.0),
                "dynamic_friction_range": (0.3, 2.0),
                "per_env": True,
                "log_uniform": False,
            }
        )


@configclass
class K1FlatGatingCfg_PLAY(K1FlatGatingCfg):
    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 0.1
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.commands.base_velocity.debug_vis = True


@configclass
class K1FlatTransitionCfg_PLAY(K1FlatTransitionCfg):
    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 0.1
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.commands.base_velocity.debug_vis = True


@configclass
class K1FlatTransitionTurnFastCfg(K1FlatGatingCfg):
    """回転 expert の「歩行中からの進入」追加学習用 (2026-11-05)。

    経路追従セッションの依頼 (pivot の固定コスト削減) の実測で、1.0 m/s で歩行中に
    pivot へ切り替えると **転倒 31.6 %**、ゲートを外して回転 expert 単体で駆動しても
    **25.8 %** 落ちることが分かった (`scripts/rsl_rl/eval_pivot_overhead.py`)。
    つまりゲートの混合ではなく**回転 expert が「歩容の途中・移動中から回り始める」状態を
    知らない**ことが原因。`K1FlatTurnFinetuneCfg` の ``reset_base`` 速度ランダム化
    (±1.4 m/s) は「立位姿勢のまま滑っている」初期状態でしかなく、実際の進入
    (遊脚・歩行中の関節速度・2 秒ぶんの歩行観測履歴) は分布に入っていない。

    そこでゲート学習環境 (`K1FlatGatingCfg`: 実機指令域 x±2.0 / y±1.2、
    extreme 0.6、切替頻度↑、転倒罰 -400) をそのまま使い、``MultiExpertPPO``
    (learner=turn) で**回転 expert だけを追加学習**する。歩行 expert が実際に歩いた
    状態から制御が渡るので、状態注入 (gait-state bank) は不要。

    ゲート環境との唯一の差分は早期打ち切りを切ること。デプロイは残り 15° で walk に
    倒すが、経路追従側 (`ExternalTransitionCommand`) は早期打ち切りを使わず最後まで
    回しきるので、最後の 15° と整定の練習を落とさない。

    使い方::

        ./train_transition_turnfast.sh \\
            --checkpoint /abs/path/frozen_policies/best_turn/model_7999.pt \\
            --frozen_ckpt walk=/abs/path/frozen_policies/best_walk/model_52700.pt
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.turn_early_exit_rad = 0.0
