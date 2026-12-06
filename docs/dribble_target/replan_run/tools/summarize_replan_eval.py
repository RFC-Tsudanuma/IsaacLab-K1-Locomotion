"""diag_offpath.py --replan の出力 JSON をまとめる。
使い方: python.sh summarize_replan_eval.py results/diagR59997_curve.json results/diagR59997_poly.json"""
import json, sys
import numpy as np

for f in sys.argv[1:]:
    D = json.load(open(f)); P = D["ep_stats"]; K = [e["kind"] for e in P]; n = len(P); c = D["ctrl"]
    rp = [e["replans"] for e in P]
    print(f, {
        "eps": n, "succ": round(K.count("succ") / n, 4), "fall": round(K.count("fall") / n, 4), "tout": round(K.count("tout") / n, 4),
        "replans_mean": round(float(np.mean(rp)), 2), "replans_p95": float(np.percentile(rp, 95)),
        "dist_median": c["dist_median"], "dist_p95": c["dist_p95"], "frac_gt07": c["frac_gt07"], "frac_gt10": c["frac_gt10"],
        "hard_kick": round(float(np.mean([e["fast"] for e in P])), 4),
        "t_succ_median": round(float(np.median([e["t"] for e in P if e["kind"] == "succ"] or [np.nan])), 2),
    })
