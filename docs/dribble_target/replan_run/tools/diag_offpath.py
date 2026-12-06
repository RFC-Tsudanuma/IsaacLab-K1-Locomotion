"""診断: 軌道から外れる瞬間と戻りの結果 (L10、推論だけ)。元: eval_walk.py の設定部分。
終わる直前のステップで、carrot が終点か、ボール・ロボットと終点の距離、ボールと経路の距離 (progress の点)、
エピソード中のボールと経路の距離の最大、ボールの速さを記録する。成功・転倒も比べるために記録する。"""
import argparse, importlib.metadata as metadata, json, sys
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(); parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=256); parser.add_argument("--steps", type=int, default=6000)
parser.add_argument("--output", required=True); parser.add_argument("--seed", type=int, default=4)
parser.add_argument("--recover", choices=["off", "no_term", "train"], required=True, help="off: 戻る仕組みなし (前のモデル)、no_term: 戻る仕組みあり・打ち切りなし、train: 学習と同じ")
parser.add_argument("--exit_m", type=float, default=None, help="recover_exit_m の上書き (11-10 のモデルは 0.15)")
parser.add_argument("--start", choices=["stand", "walk"], required=True, help="stand: 歩行から始めない・向き ±0.2 (前回までの評価と同じ)、walk: 全部歩行から・向き ±0.5")
parser.add_argument("--no_stops", action="store_true", help="停止点なし: 停止時間 0、参照速度と制限時間を曲率だけから計算し直す (推論ノードと同じ)")
parser.add_argument("--timeout_s", type=float, default=None)
parser.add_argument("--replan", action="store_true", help="作り直す形 (2026-12-06): 戻る動作・コース外れの打ち切りなし、0.2m で作り直し、間隔 0.5s")
parser.add_argument("--planner_prob", type=float, default=0.0, help="--replan: 経路計画に近い折れ線の割合 (0 = L10 の曲線だけ、1 = 折れ線だけ)")
parser.add_argument("--speed_stage", type=int, default=0, help="速さの段 (cfg.speed_stages の番号) に固定")
AppLauncher.add_app_launcher_args(parser); args = parser.parse_args(); args.headless = True
app = AppLauncher(args).app
import gymnasium as gym, torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402
import isaaclab_k1_locomotion.tasks  # noqa: E402, F401
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../scripts/rsl_rl")); import stage_transition_utils  # noqa: E402
TASK = "Isaac-Velocity-Flat-K1-Dribble-Target-v0"
cfg = parse_env_cfg(TASK, num_envs=args.num_envs); cfg.seed = args.seed
cfg.commands.dribble_target.debug_vis = False
cfg.events.push_ball = None
if args.start == "stand":
    cfg.events.reset_from_walk = None; cfg.events.reset_base.params["pose_range"]["yaw"] = (-0.2, 0.2)
else:
    cfg.events.reset_from_walk.params["prob"] = 1.0; cfg.events.reset_base.params["pose_range"]["yaw"] = (-0.5, 0.5)
print(f"[tos] start={args.start} yaw={cfg.events.reset_base.params['pose_range']['yaw']}", flush=True)
cfg.curriculum.dribble_target_range = None  # レベルは下で L10 に固定する
if getattr(cfg.curriculum, "speed_stage", None) is not None: cfg.curriculum.speed_stage = None  # 段は下で固定する
if args.exit_m is not None:
    cfg.commands.dribble_target.recover_exit_m = args.exit_m
print(f"[tos] recover_exit_m={cfg.commands.dribble_target.recover_exit_m}", flush=True)
if args.recover == "off":
    cfg.commands.dribble_target.recover_enter_m = None
elif args.recover == "no_term":
    cfg.commands.dribble_target.recover_timeout_s = 1e9; cfg.commands.dribble_target.recover_max_m = 1e9
if args.timeout_s is not None: cfg.commands.dribble_target.recover_timeout_s = args.timeout_s
if args.replan:
    _c = cfg.commands.dribble_target
    _c.recover_enter_m = None; _c.replan_dist_m = 0.2; _c.replan_lockout_s = 0.5; _c.replan_curve_anchor_m = 1.0
    _c.planner_polyline_prob = args.planner_prob; _c.generator_no_stops = True
    cfg.terminations.off_path_dribble = None
    cfg.rewards.termination_penalty.params = {"term_keys": ["base_contact", "base_height", "ball_too_far"]}
    print(f"[diag] 作り直す形: planner_prob={args.planner_prob}", flush=True)
print(f"[diag] recover_timeout_s={cfg.commands.dribble_target.recover_timeout_s}", flush=True)
cfg.events.randomize_observation_delays.params["ball_delay_range_s"] = (0.1, 0.1)
cfg.events.randomize_observation_delays.params["localization_delay_range_s"] = (0.17, 0.17)
cfg.events.randomize_joint_velocity_limits.params["limit_ranges"] = {".*": (1000.0, 1000.0)}
for t in vars(cfg.curriculum).values():
    p = getattr(t, "params", None)
    if isinstance(p, dict) and "end_step" in p: p["start_step"], p["end_step"] = -1, 0
agent = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point"), metadata.version("rsl-rl-lib"))
env = gym.make(TASK, cfg=cfg); u = env.unwrapped; w = RslRlVecEnvWrapper(env)
runner = OnPolicyRunner(w, stage_transition_utils.filter_unsupported_alg_args(agent.to_dict()), log_dir=None, device="cuda:0")
stage_transition_utils.load_for_inference(runner, args.checkpoint); pol = runner.get_inference_policy(device="cuda:0")
cmd = u.command_manager.get_term("dribble_target"); n, dev, dt = u.num_envs, u.device, u.step_dt
cmd.env_level[:] = len(cmd.pools) - 1; print(f"[tos] レベル L{len(cmd.pools)} に固定、recover={args.recover}", flush=True)
_ss = cmd.cfg.speed_stages
if _ss:
    cmd.env_speed_stage[:] = args.speed_stage; cmd.env_speed_mixed[:] = False
    _sp = dict(cmd.speed_params); _sp.update({k: float(_ss[args.speed_stage][k]) for k in ("v_max", "a_lat_max", "a_acc", "a_dec")})
else:
    assert args.speed_stage == 0; _sp = cmd.speed_params
print(f"[tos] 速さの段 {args.speed_stage}: {_sp}", flush=True)
n_rec = torch.zeros(n, device=dev); t_rec = torch.zeros(n, device=dev); prev_rec = torch.zeros(n, dtype=torch.bool, device=dev)
if args.no_stops:
    from isaaclab_k1_locomotion.tasks.manager_based.dribble_target.mdp.commands import path_speed_profile
    _orig = cmd._resample_dense
    def _no_stop(env_ids, rel, cnt, start):
        _orig(env_ids, rel, cnt, start)
        c = cmd.cfg
        v, t = path_speed_profile(cmd.path_w[env_ids], cmd.path_n[env_ids], c.dense_spacing, _sp)
        cmd.path_v[env_ids] = v; cmd.path_hold[env_ids] = 0.0; cmd.stop_idx[env_ids] = c.dense_max_points
        g = cmd.env_generated[env_ids]
        cmd.time_limit_s[env_ids] = torch.where(g, (t * c.generated_time_limit_scale + c.time_limit_margin_s).clamp(max=c.generated_time_limit_max_s), cmd.time_limit_s[env_ids])
        cmd._dense_targets(env_ids)
    cmd._resample_dense = _no_stop
    print("[tos] 停止点なし", flush=True)

# ---- 診断: 戻り中に入った瞬間と、戻りの結果 (戻れた / 5 秒で打ち切り / 2m) ----
import math
ball, robot = u.scene["soccer_ball"], u.scene["robot"]; ar = torch.arange(n, device=dev)
sp = cmd.cfg.dense_spacing; K = 3  # 曲率は ±0.3m の向きの変化から
def feats():
    p = cmd.progress; last = cmd.path_n - 1; c = cmd.carrot
    P = cmd.path_w
    def tan(i):
        i = i.clamp(min=0); a = torch.minimum(i, last - 1)
        t = P[ar, a + 1] - P[ar, a]; return t / t.norm(dim=1, keepdim=True).clamp(min=1e-6)
    t0, ta, tb = tan(p), tan(p - K), tan(p + K)
    ang = torch.atan2(ta[:, 0] * tb[:, 1] - ta[:, 1] * tb[:, 0], (ta * tb).sum(1))
    kappa = ang / (2 * K * sp)  # 左回りが正
    # 前方 1m の最大 |曲率|
    kmax = torch.zeros(n, device=dev)
    for s in range(0, 10, 2):
        q = p + s; t1, t2 = tan(q - K), tan(q + K)
        kmax = torch.maximum(kmax, torch.atan2(t1[:, 0] * t2[:, 1] - t1[:, 1] * t2[:, 0], (t1 * t2).sum(1)).abs() / (2 * K * sp))
    b = ball.data.root_pos_w[:, :2]; bv = ball.data.root_lin_vel_w[:, :2]; r = robot.data.root_pos_w[:, :2]
    d = b - P[ar, p]; nrm = torch.stack([-t0[:, 1], t0[:, 0]], 1)  # 左向き
    lat = (d * nrm).sum(1); side = torch.sign(lat); side = torch.where(side == 0, torch.ones_like(side), side)
    out = nrm * side.unsqueeze(1)  # 経路から外へ向かう向き
    tc = tan(c)
    along_c = ((b - P[ar, c]) * tc).sum(1)  # >0: ボールが目標の点より先
    rb = r - b
    yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)[2]
    hd = torch.stack([torch.cos(yaw), torch.sin(yaw)], 1)
    to_c = P[ar, c] - b; to_c = to_c / to_c.norm(dim=1, keepdim=True).clamp(min=1e-6)
    return {
        "dist": cmd.path_dist.clone(), "kappa": kappa, "kmax1m": kmax, "v_ref": cmd.v_ref.clone(),
        "v_path_at_p": cmd.path_v[ar, p],
        "ball_speed": bv.norm(dim=1), "ball_v_tan": (bv * t0).sum(1), "ball_v_out": (bv * out).sum(1),
        "robot_v": robot.data.root_lin_vel_w[:, :2].norm(dim=1),
        "along_c": along_c, "carrot_dist": (P[ar, c] - b).norm(dim=1),
        "robot_tan": (rb * t0).sum(1), "robot_out": (rb * out).sum(1), "robot_ball": rb.norm(dim=1),
        "head_vs_toc": torch.rad2deg(torch.acos((hd * to_c).sum(1).clamp(-1, 1))),
        "turn_out": (kappa * side) < 0,  # 外れた側がカーブの外側か
        "prog": p.float() / last.clamp(min=1).float(), "t_ep": u.episode_length_buf.float() * dt,
    }
import isaaclab.utils.math as math_utils
H = int(1.0 / dt)
hist = []  # 直前 1 秒の特徴 (リング)
first = torch.ones(n, dtype=torch.bool, device=dev)
prev_rec = torch.zeros(n, dtype=torch.bool, device=dev)
open_ev = [None] * n; events = []; ep_kind = []
def take(f, e): return {k: (bool(v[e]) if v.dtype == torch.bool else round(float(v[e]), 4)) for k, v in f.items()}
# ---- ボールの制御の指標 (2026-12-02): ロボットとボールの距離、強い蹴り、ボールの向きのずれ ----
BINS = 500; hist_d = torch.zeros(BINS, device=dev)  # 0.01 m 刻み (5 m まで)
ep_steps = torch.zeros(n, device=dev); ep_gt07 = torch.zeros(n, device=dev); ep_gt10 = torch.zeros(n, device=dev); ep_max = torch.zeros(n, device=dev)
ep_rp = torch.zeros(n, device=dev); ep_fast = torch.zeros(n, device=dev); ep_angsum = torch.zeros(n, device=dev); ep_angn = torch.zeros(n, device=dev)
ep_stats = []
w.reset(); obs = w.get_observations()
with torch.no_grad():
    for step in range(args.steps):
        f = feats(); hist.append(f); hist = hist[-H:]
        rec = cmd.recovering.clone()
        for e in torch.nonzero(rec & ~prev_rec & ~first).flatten().tolist():
            open_ev[e] = {"entry": take(f, e), "pre1s": take(hist[0], e), "pre05s": take(hist[len(hist) // 2], e), "mid": None, "t0": step}
        for e in torch.nonzero(rec & prev_rec & ~first).flatten().tolist():
            ev = open_ev[e]
            if ev is not None and ev["mid"] is None and step - ev["t0"] >= int(1.5 / dt): ev["mid"] = take(f, e)
        for e in torch.nonzero(~rec & prev_rec).flatten().tolist():
            ev = open_ev[e]
            if ev is not None: ev["out"] = "back"; ev["dur"] = (step - ev["t0"]) * dt; events.append(ev); open_ev[e] = None
        prev_rec = rec
        rbd = f["robot_ball"]; live = ~first
        hist_d += torch.bincount((rbd[live] / 0.01).long().clamp(max=BINS - 1), minlength=BINS).float()
        ep_steps += 1; ep_gt07 += (rbd > 0.7).float(); ep_gt10 += (rbd > 1.0).float(); ep_max = torch.maximum(ep_max, rbd)
        ep_fast += (f["ball_speed"] > cmd.v_ref_ball + 0.3).float()
        mv = f["ball_speed"] > 0.2
        bvn = ball.data.root_lin_vel_w[:, :2] / f["ball_speed"].clamp(min=1e-6).unsqueeze(1)
        to_c2 = cmd.path_w[ar, cmd.carrot] - ball.data.root_pos_w[:, :2]; to_c2 = to_c2 / to_c2.norm(dim=1, keepdim=True).clamp(min=1e-6)
        ep_angsum += torch.where(mv, torch.rad2deg(torch.acos((bvn * to_c2).sum(1).clamp(-1, 1))), torch.zeros_like(rbd)); ep_angn += mv.float()
        cmd_planner_prev = cmd.env_planner.clone() if hasattr(cmd, "env_planner") else torch.zeros(n, dtype=torch.bool, device=dev)
        obs, _, dones, _ = w.step(pol(obs)); dones = dones.bool()
        if hasattr(cmd, "replanned"): ep_rp += (cmd.replanned & ~dones).float()
        tm = u.termination_manager
        kinds = {"succ": tm.get_term("ball_reached_target"), "tout": tm.get_term("time_out"), "fall": tm.get_term("base_height") | tm.get_term("base_contact"), "off": (tm.get_term("off_path_dribble") if "off_path_dribble" in tm.active_terms else torch.zeros_like(dones)), "far": tm.get_term("ball_too_far")}
        for e in torch.nonzero(dones).flatten().tolist():
            k = next((nm for nm, v in kinds.items() if bool(v[e])), "other")
            if not bool(first[e]):
                ep_kind.append(k)
                T = float(ep_steps[e])
                ep_stats.append({"kind": k, "t": round(T * dt, 2), "gt07": round(float(ep_gt07[e]) / T, 4), "gt10": round(float(ep_gt10[e]) / T, 4),
                                 "max": round(float(ep_max[e]), 3), "fast": round(float(ep_fast[e]) / T, 4),
                                 "ang": round(float(ep_angsum[e]) / max(float(ep_angn[e]), 1.0), 2), "replans": int(ep_rp[e]),
                                 "planner": bool(cmd_planner_prev[e])})
            for _b in (ep_steps, ep_gt07, ep_gt10, ep_max, ep_fast, ep_angsum, ep_angn, ep_rp): _b[e] = 0.0
            ev = open_ev[e]
            if ev is not None:
                ev["out"] = "off_" + ("far" if f["dist"][e] > 1.5 else "timeout") if k == "off" else "ended_" + k
                ev["dur"] = (step - ev["t0"]) * dt; ev["end"] = take(f, e); events.append(ev); open_ev[e] = None
        first &= ~dones; prev_rec &= ~dones
        if step % 1000 == 0: print(f"[diag] step {step} events {len(events)} eps {len(ep_kind)}", flush=True)
cdf = torch.cumsum(hist_d, 0) / hist_d.sum().clamp(min=1)
q = lambda x: round(float(torch.searchsorted(cdf, torch.tensor(x, device=dev))) * 0.01 + 0.005, 3)
ctrl = {"dist_median": q(0.5), "dist_p95": q(0.95), "frac_gt07": round(float(hist_d[70:].sum() / hist_d.sum()), 4), "frac_gt10": round(float(hist_d[100:].sum() / hist_d.sum()), 4), "dist_max": round(max([x["max"] for x in ep_stats] or [0.0]), 3)}
print(f"[diag] ボールの制御: {ctrl}", flush=True)
json.dump({"events": events, "ep_kind": ep_kind, "ep_stats": ep_stats, "ctrl": ctrl}, open(args.output, "w"))
print(f"[diag] 終了 events {len(events)} eps {len(ep_kind)} → {args.output}", flush=True)
env.close(); app.close()
