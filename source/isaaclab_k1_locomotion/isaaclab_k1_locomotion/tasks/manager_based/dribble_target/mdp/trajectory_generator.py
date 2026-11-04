# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""連続的でランダムな局所軌道と参照速度を作る学習用コースジェネレータ (numpy、学習にはまだつないでいない)。

固定の形 (L 字・C 字など) の代わりに、経路計画器が出すような「任意の曲率と参照速度」を持つ軌道を作る。

作り方:
1. セグメント (直線 / 円弧 / S 字 / 停止と再加速) をランダムな順につなぎ、弧長 s ごとの曲率 κ(s) を作る。
   曲率が変わるところは、曲率の変化速度 dκ/ds で直線的に移る (クロソイド)。
2. κ(s) を積分して (x, y) を作る。始点 (0, 0)、始めの向き +x (ローカル座標。呼び出し側で回す)。
3. 参照速度: 前方 lookahead_m の最大 |κ| から v = min(v_max, sqrt(a_lat_max / |κ|)) で上限を決め、
   前向き (加速度 a_acc) と後ろ向き (減速度 a_dec) の 2 パスで台形の加減速にする。
   始点・終点・停止点では 0。停止点では 0 を hold_s 秒保つ。
4. 時間 (Σ ds / v + 停止時間) がエピソードの長さ U(30, 60) 秒に届くまでセグメントを足し、届いたところで切る。

出力 (generate の戻り値):
* points (N, 2): ウェイポイントの (x, y)、間隔 waypoint_spacing
* speeds (N,): 各ウェイポイントの参照速度 [m/s]
停止時間は、出力の形を (N, 2) / (N,) のままにするため別に ``last_hold_s`` (N,) に入れる
(停止点のウェイポイントだけ保つ秒数、それ以外は 0)。
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np


@dataclasses.dataclass
class TrajectoryGeneratorCfg:
    """範囲は U(min, max)。"""

    straight_length: tuple[float, float] = (1.0, 8.0)
    """直線の長さ [m]。"""

    turn_radius: tuple[float, float] = (0.5, 3.0)
    """円弧・S 字の旋回半径 [m] (曲率の逆数)。"""

    arc_angle_deg: tuple[float, float] = (45.0, 180.0)
    """円弧で向きを変える角度 [deg]。"""

    s_reversal_interval: tuple[float, float] = (1.0, 3.0)
    """S 字の曲率が反転する間隔 [m] (片側の弧の長さ)。"""

    s_num_reversals: tuple[int, int] = (2, 4)
    """S 字の片側の弧の数 (両端を含む整数の範囲)。"""

    curvature_rate: tuple[float, float] = (0.5, 3.0)
    """曲率の変化速度 dκ/ds [1/m^2]。エピソードごとに 1 つ選ぶ。小さいほど直進から旋回へ滑らかに移る。"""

    stop_hold_s: tuple[float, float] = (1.0, 3.0)
    """停止の長さ [s]。"""

    stop_run_in: float = 1.0
    """停止のあとの再加速の直線 [m] (停止点はこの直線の始め)。"""

    segment_probs: tuple[float, float, float, float] = (0.35, 0.3, 0.2, 0.15)
    """直線 / 円弧 / S 字 / 停止 の選ばれる割合。"""

    v_max: float = 0.8
    """基準の最大参照速度 [m/s]。"""

    a_lat_max: float = 0.25
    """曲率で速度を決める横加速度の上限 [m/s^2]。半径 0.5m で 0.35m/s、1m で 0.5m/s、2.56m 以上で v_max。"""

    a_acc: float = 0.4
    """加速度の上限 [m/s^2]。"""

    a_dec: float = 0.5
    """減速度の上限 [m/s^2]。"""

    lookahead_m: float = 1.0
    """先読み曲率を見る前方の距離 [m]。"""

    episode_time_s: tuple[float, float] = (30.0, 60.0)
    """1 エピソード分の時間 [s]。"""

    ds: float = 0.02
    """積分の刻み [m]。"""

    waypoint_spacing: float = 0.2
    """出力のウェイポイントの間隔 [m]。"""


def limit_accel(v_cap: np.ndarray, ds: float, a_acc: float, a_dec: float) -> np.ndarray:
    """速度の上限 v_cap (等間隔 ds) を、加速度 a_acc・減速度 a_dec で到達できる速度に下げる (台形の加減速)。

    前向き: v_i^2 = min(v_cap_i^2, v_{i-1}^2 + 2 a_acc ds)。展開すると
    v_i^2 = 2 a ds i + min_{j<=i} (v_cap_j^2 - 2 a ds j) なので累積の最小で求まる。後ろ向き (減速) は逆順で同じ。
    """
    w = v_cap.astype(np.float64) ** 2
    i = np.arange(len(w))
    w = np.minimum(w, 2 * a_acc * ds * i + np.minimum.accumulate(w - 2 * a_acc * ds * i))
    r = w[::-1]
    r = np.minimum(r, 2 * a_dec * ds * i + np.minimum.accumulate(r - 2 * a_dec * ds * i))
    return np.sqrt(np.maximum(r[::-1], 0.0))


_STRAIGHT, _ARC, _S, _STOP = range(4)
_SEGMENT_NAMES = ("straight", "arc", "s_curve", "stop")


class TrajectoryGenerator:
    """ランダムな局所軌道と参照速度を作る。``generate()`` で 1 エピソード分。"""

    def __init__(self, cfg: TrajectoryGeneratorCfg | None = None, seed: int | None = None):
        self.cfg = cfg or TrajectoryGeneratorCfg()
        self.rng = np.random.default_rng(seed)
        self.last: dict | None = None
        self.last_hold_s: np.ndarray | None = None

    # ---- セグメント → 目標曲率の列 ----

    def _u(self, rng: tuple[float, float]) -> float:
        return float(self.rng.uniform(rng[0], rng[1]))

    def _segment(self) -> tuple[int, list[tuple[float, float]], float]:
        """(種類, [(長さ, 目標曲率), ...], 停止時間) を返す。停止は区間の始めに置く。"""
        c = self.cfg
        kind = int(self.rng.choice(4, p=np.asarray(c.segment_probs) / sum(c.segment_probs)))
        if kind == _STRAIGHT:
            return kind, [(self._u(c.straight_length), 0.0)], 0.0
        if kind == _ARC:
            r = self._u(c.turn_radius)
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            return kind, [(math.radians(self._u(c.arc_angle_deg)) * r, sign / r)], 0.0
        if kind == _S:
            r = self._u(c.turn_radius)
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            n = int(self.rng.integers(c.s_num_reversals[0], c.s_num_reversals[1] + 1))
            return kind, [(self._u(c.s_reversal_interval), sign * (-1) ** i / r) for i in range(n)], 0.0
        return kind, [(c.stop_run_in, 0.0)], self._u(c.stop_hold_s)

    # ---- 曲率 → 経路 ----

    @staticmethod
    def _curvature_profile(pieces: list[tuple[float, float]], ds: float, rate: float) -> np.ndarray:
        """区間ごとの目標曲率を、変化速度 rate で直線的に追いかける κ(s) にする (各区間の長さは保つ)。"""
        out = []
        k = 0.0
        for L, t in pieces:  # 区間の中では、目標に届くまで直線的に変え、届いたら一定
            m = max(int(round(L / ds)), 1)
            i = np.arange(1, m + 1)
            out.append(k + np.sign(t - k) * np.minimum(i * rate * ds, abs(t - k)))
            k = float(out[-1][-1])
        return np.concatenate(out)

    @staticmethod
    def _integrate(kappa: np.ndarray, ds: float) -> np.ndarray:
        heading = np.concatenate([[0.0], np.cumsum(kappa[:-1] * ds)])
        xy = np.cumsum(np.stack([np.cos(heading), np.sin(heading)], 1) * ds, axis=0)
        return np.concatenate([np.zeros((1, 2)), xy], 0)[: len(kappa)]

    # ---- 参照速度 ----

    def _speed_profile(self, kappa: np.ndarray, stop_mask: np.ndarray) -> np.ndarray:
        c = self.cfg
        n = len(kappa)
        w = max(int(round(c.lookahead_m / c.ds)), 1)
        ak = np.abs(kappa)
        # 前方 lookahead_m の最大 |κ| (末尾は端の値で埋める)
        padded = np.concatenate([ak, np.full(w, ak[-1])])
        look = np.lib.stride_tricks.sliding_window_view(padded, w + 1)[:n].max(axis=1)
        v = np.minimum(c.v_max, np.sqrt(c.a_lat_max / np.maximum(look, 1e-6)))
        v[0] = 0.0
        v[-1] = 0.0
        v[stop_mask] = 0.0
        return limit_accel(v, c.ds, c.a_acc, c.a_dec)

    @staticmethod
    def _time(v: np.ndarray, ds: float, hold: np.ndarray) -> np.ndarray:
        """各点に着く時刻 (停止時間を含む)。台形則、v = 0 の区間は平均速度で割らないよう下限を置く。"""
        vm = np.maximum(0.5 * (v[1:] + v[:-1]), 1e-3)
        return np.concatenate([[0.0], np.cumsum(ds / vm)]) + np.cumsum(hold)

    # ---- 本体 ----

    def generate(self) -> tuple[np.ndarray, np.ndarray]:
        """1 エピソード分の (points (N, 2), speeds (N,)) を返す。"""
        c = self.cfg
        t_goal = self._u(c.episode_time_s)
        rate = self._u(c.curvature_rate)
        pieces: list[tuple[float, float]] = []
        stops: list[tuple[float, float]] = []  # (弧長, 停止時間)
        kinds: list[tuple[float, int]] = []  # (始まりの弧長, 種類)
        length = 0.0
        while True:
            kind, segs, hold = self._segment()
            if kind == _STOP and (not pieces or (stops and length - stops[-1][0] < 1.0)):
                continue  # 始点 (もともと速度 0) と、停止の直後の停止は作らない
            kinds.append((length, kind))
            if hold > 0.0:
                stops.append((length, hold))
            pieces += segs
            length += sum(L for L, _ in segs)
            kappa, v, hold_arr, t = self._profile(pieces, stops, rate)
            if t[-1] >= t_goal:
                break
        # 時間が t_goal を超えたところで切り、終点で止まるように速度を作り直す
        cut = int(np.searchsorted(t, t_goal)) + 1
        kappa, v, hold_arr, t = self._profile(pieces, stops, rate, n_max=cut)
        xy = self._integrate(kappa, c.ds)
        # 等間隔のウェイポイントに間引く (停止点は必ず残す)
        step = max(int(round(c.waypoint_spacing / c.ds)), 1)
        idx = np.unique(np.concatenate([np.arange(0, len(xy), step), [len(xy) - 1], np.nonzero(hold_arr)[0]]))
        self.last = {"xy_dense": xy, "kappa": kappa, "v_dense": v, "t": t, "hold": hold_arr, "idx": idx,
                     "kinds": kinds, "curvature_rate": rate, "t_goal": t_goal}
        self.last_hold_s = hold_arr[idx]
        return xy[idx], v[idx]

    def _profile(self, pieces, stops, rate, n_max: int | None = None):
        c = self.cfg
        kappa = self._curvature_profile(pieces, c.ds, rate)
        if n_max is not None:
            kappa = kappa[:n_max]
        hold = np.zeros(len(kappa))
        for s, h in stops:
            i = int(round(s / c.ds))
            if 0 < i < len(kappa) - int(round(1.0 / c.ds)):  # 終点の手前 1m より後ろの停止は置かない (終点でもともと止まる)
                hold[i] = h
        v = self._speed_profile(kappa, hold > 0.0)
        return kappa, v, hold, self._time(v, c.ds, hold)

    # ---- 確認用 ----

    def plot_trajectory(self, path: str | None = None, ax=None):
        """直前に generate した軌道を、参照速度の色で描く (下段は弧長に対する速度と曲率)。"""
        import matplotlib

        if path is not None:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if self.last is None:
            self.generate()
        d = self.last
        xy, v, k, t = d["xy_dense"], d["v_dense"], d["kappa"], d["t"]
        s = np.arange(len(xy)) * self.cfg.ds
        if ax is None:
            fig, (a0, a1) = plt.subplots(2, 1, figsize=(8, 10), gridspec_kw={"height_ratios": [3, 1.2]})
        else:
            fig, a0, a1 = ax.figure, ax, None
        sc = a0.scatter(xy[:, 0], xy[:, 1], c=v, s=3, cmap="viridis", vmin=0.0, vmax=self.cfg.v_max)
        wp = xy[d["idx"]]
        a0.plot(wp[:, 0], wp[:, 1], ".", color="0.6", ms=2)
        st = np.nonzero(d["hold"])[0]
        a0.plot(xy[st, 0], xy[st, 1], "rs", ms=7, label="stop")
        a0.plot(*xy[0], "k^", ms=9, label="start")
        a0.plot(*xy[-1], "k*", ms=11, label="end")
        a0.set_aspect("equal")
        a0.grid(alpha=0.3)
        a0.legend(loc="best")
        a0.set_title(f"length {s[-1]:.1f} m, time {t[-1]:.1f} s, dk/ds {d['curvature_rate']:.2f}")
        fig.colorbar(sc, ax=a0, label="v_ref [m/s]")
        if a1 is not None:
            a1.plot(s, v, label="v_ref [m/s]")
            a1.plot(s, k, label="curvature [1/m]", alpha=0.7)
            for s0, kind in d["kinds"]:
                a1.axvline(s0, color="0.8", lw=0.8)
                a1.text(s0, 1.9, _SEGMENT_NAMES[kind], fontsize=7, rotation=90, va="top")
            a1.set_xlabel("s [m]")
            a1.set_ylim(-2.1, 2.1)
            a1.grid(alpha=0.3)
            a1.legend(loc="lower right")
        fig.tight_layout()
        if path is not None:
            fig.savefig(path, dpi=110)
            plt.close(fig)
        return fig


def generate_pool(cfg: TrajectoryGeneratorCfg, num: int, max_points: int, seed: int = 0, cache_dir: str | None = None) -> dict:
    """学習で使う軌道を ``num`` 本まとめて作る (リセットのたびに作ると遅いので、最初に作って選ぶ)。

    戻り値 (numpy): points (num, max_points, 2) / speeds / hold_s (num, max_points) / count (num,) / time_s (num,)。
    count 以降の点は最後の点で埋める (速度 0、停止 0)。max_points を超える軌道は作り直す。
    cache_dir があれば、cfg と num / seed が同じときは保存したものを読む。
    """
    import hashlib
    import os

    key = hashlib.sha1(repr((dataclasses.asdict(cfg), num, max_points, seed)).encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, f"traj_pool_{key}.npz") if cache_dir else None
    if path and os.path.exists(path):
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    gen = TrajectoryGenerator(cfg, seed=seed)
    pts = np.zeros((num, max_points, 2), np.float32)
    vel = np.zeros((num, max_points), np.float32)
    hold = np.zeros((num, max_points), np.float32)
    cnt = np.zeros(num, np.int64)
    tim = np.zeros(num, np.float32)
    i = 0
    while i < num:
        p, v = gen.generate()
        if len(p) > max_points:
            continue
        n = len(p)
        pts[i, :n], pts[i, n:] = p, p[-1]
        vel[i, :n] = v
        hold[i, :n] = gen.last_hold_s
        cnt[i] = n
        tim[i] = gen.last["t"][-1]
        i += 1
    out = {"points": pts, "speeds": vel, "hold_s": hold, "count": cnt, "time_s": tim}
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(path, **out)
    return out
