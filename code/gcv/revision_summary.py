"""Summarise the revision runs (Addendum R).

    python -m gcv.revision_summary results/revision

Writes into <out>/:
  points.csv     mean over runs and the run-level spread (min, quartiles, max) of
                 every metric, view, model and trait
  intervals.csv  95% intervals from a customer-level bootstrap: customers are
                 resampled once per replicate and the same draw is applied to every
                 run, so customers who appear in several splits are not counted as
                 independent ('selected' recommender and attacker)
  verdicts.csv   the locked pass marks (T2, T4, T5) per view. T4 uses all-category
                 NDCG (as in Addendum A); new-category NDCG is reported as secondary
  frontier.csv   worst-trait AUC and TPR at 1% FPR against utility gain kept
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd


def weighted_auc(y, p, W):
    """AUC for each row of weights W (B x n), y in {0,1}. Ties get half credit."""
    order = np.argsort(p, kind="mergesort")
    y, p, W = y[order], p[order], W[:, order]
    pos, neg = W * (y == 1), W * (y == 0)
    _, start = np.unique(p, return_index=True)          # groups of tied scores
    pg = np.add.reduceat(pos, start, axis=1)
    ng = np.add.reduceat(neg, start, axis=1)
    cneg_before = np.cumsum(ng, axis=1) - ng
    num = (pg * (cneg_before + 0.5 * ng)).sum(axis=1)
    den = pos.sum(axis=1) * neg.sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), 0.5)


def weighted_tpr_at_fpr(y, p, W, target):
    """TPR at a fixed FPR for each row of weights, with linear interpolation
    between ROC points (as in gcv.revision.tpr_at_fpr)."""
    order = np.argsort(-p, kind="mergesort")
    y, p, W = y[order], p[order], W[:, order]
    _, first = np.unique(-p, return_index=True)
    ends = np.append(first[1:], len(p)) - 1
    tp = np.cumsum(W * (y == 1), axis=1)[:, ends]
    fp = np.cumsum(W * (y == 0), axis=1)[:, ends]
    P, N = tp[:, -1:], fp[:, -1:]
    tpr = np.hstack([np.zeros((W.shape[0], 1)), tp / np.where(P > 0, P, 1)])
    fpr = np.hstack([np.zeros((W.shape[0], 1)), fp / np.where(N > 0, N, 1)])
    out = np.empty(W.shape[0])
    for i in range(W.shape[0]):
        out[i] = np.interp(target, fpr[i], tpr[i])
    return out


def main(out, n_boot=1000, seed=0):
    cfg = json.load(open(os.path.join(out, "config.json")))
    parts = sorted(glob.glob(os.path.join(out, "parts", "*.csv")))
    rows = pd.concat([pd.read_csv(f, keep_default_na=False) for f in parts], ignore_index=True)

    g = rows.groupby(["view", "metric", "model"])["value"]
    points = g.agg(mean="mean", min="min", q1=lambda v: v.quantile(.25), median="median",
                   q3=lambda v: v.quantile(.75), max="max", n_runs="count").reset_index()
    points.to_csv(os.path.join(out, "points.csv"), index=False)

    # ---- customer-level bootstrap, same customer draw across all runs
    npz = [np.load(f.replace(".csv", ".npz"), allow_pickle=True) for f in parts]  # our own files; user ids are strings
    all_users = np.unique(np.concatenate([z["user_id"] for z in npz]))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(all_users), (n_boot, len(all_users)))
    counts = np.zeros((n_boot, len(all_users)), dtype=np.float32)
    for b in range(n_boot):
        counts[b] = np.bincount(draws[b], minlength=len(all_users))
    pos_of = {u: i for i, u in enumerate(all_users)}

    view_names = sorted({k.split("__")[1] for k in npz[0].files if k.startswith("ndcg_all__")})
    traits = sorted({k.split("__")[1] for k in npz[0].files if k.startswith("y__")})
    acc = {}
    for z in npz:
        W = counts[:, [pos_of[u] for u in z["user_id"]]]
        for v in view_names:
            for u in ("all", "new"):
                a = z[f"ndcg_{u}__{v}"].astype(float)
                ok = ~np.isnan(a)
                val = (W[:, ok] * a[ok]).sum(axis=1) / W[:, ok].sum(axis=1)
                acc.setdefault((v, f"ndcg_{u}"), []).append(val)
            for t in traits:
                y = z[f"y__{t}"].astype(int)
                p = z[f"p__{v}__{t}"].astype(float)
                ok = (y >= 0) & ~np.isnan(p)
                yy, pp, ww = y[ok], p[ok], W[:, ok]
                acc.setdefault((v, f"auc__{t}"), []).append(weighted_auc(yy, pp, ww))
                acc.setdefault((v, f"tpr_at_1fpr__{t}"), []).append(
                    weighted_tpr_at_fpr(yy, pp, ww, 0.01))
                acc.setdefault((v, f"tpr_at_5fpr__{t}"), []).append(
                    weighted_tpr_at_fpr(yy, pp, ww, 0.05))
    ints = []
    for (v, m), lst in acc.items():
        boot = np.mean(np.vstack(lst), axis=0)        # mean over runs, per replicate
        ints.append(dict(view=v, metric=m, model="selected",
                         lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5))))
    ints = pd.DataFrame(ints)
    ints.to_csv(os.path.join(out, "intervals.csv"), index=False)
    # replicate-level means, kept for paired intervals and verdict uncertainty
    np.savez_compressed(os.path.join(out, "bootstrap_replicates.npz"),
                        **{f"{v}|{m}": np.mean(np.vstack(lst), axis=0) for (v, m), lst in acc.items()})

    # ---- verdicts on the locked pass marks
    th = cfg["revision"]["thresholds"]
    sel = points[points.model == "selected"].set_index(["view", "metric"])["mean"]
    pop_new = sel[("V0_popularity", "ndcg_new")]
    aff_new = sel[("AFF3_full_affinity", "ndcg_new")]
    pop_all = sel[("V0_popularity", "ndcg_all")]
    aff_all = sel[("AFF3_full_affinity", "ndcg_all")]
    ver, fr = [], []
    for v in view_names:
        gain_new = (sel[(v, "ndcg_new")] - pop_new) / (aff_new - pop_new) if aff_new > pop_new else np.nan
        gain_all = (sel[(v, "ndcg_all")] - pop_all) / (aff_all - pop_all) if aff_all > pop_all else np.nan
        d = dict(view=v, util_gain_kept_new=round(gain_new, 3), util_gain_kept_all=round(gain_all, 3),
                 T4=bool(gain_all >= th["T4_gain_kept"]))
        t2_all, t5_all, worst_auc, worst_tpr = True, True, 0.0, 0.0
        for t in traits:
            a = sel[(v, f"auc__{t}")]
            a1 = sel[("V1_raw_history", f"auc__{t}")]
            removed = (a1 - a) / (a1 - 0.5) if a1 > 0.5 else np.nan
            ok2 = (a <= th["T2_auc_max"]) or (removed >= th["T2_removed_frac"])
            tp = sel[(v, f"tpr_at_1fpr__{t}")]
            ok5 = tp <= th["T5_tpr_at_1fpr_max"]
            d[f"auc_{t}"], d[f"tpr1_{t}"] = round(a, 3), round(tp, 3)
            d[f"T2_{t}"], d[f"T5_{t}"] = bool(ok2), bool(ok5)
            t2_all &= bool(ok2)
            t5_all &= bool(ok5)
            worst_auc, worst_tpr = max(worst_auc, a), max(worst_tpr, tp)
        d.update(T2_all=t2_all, T5_all=t5_all,
                 passes_all=bool(d["T4"] and t2_all and t5_all))
        ver.append(d)
        fr.append(dict(view=v, util_gain_kept_new=gain_new, util_gain_kept_all=gain_all,
                       worst_auc=worst_auc, worst_tpr_at_1fpr=worst_tpr))
    pd.DataFrame(ver).to_csv(os.path.join(out, "verdicts.csv"), index=False)
    pd.DataFrame(fr).to_csv(os.path.join(out, "frontier.csv"), index=False)
    print(pd.DataFrame(fr).round(3).to_string(index=False))
    print(f"wrote points.csv, intervals.csv, verdicts.csv, frontier.csv in {out}")


if __name__ == "__main__":
    main(sys.argv[1], n_boot=int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
