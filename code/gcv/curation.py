"""Addendum A1: allow-list curation for the category-affinity view.

    python -m gcv.curation configs/open_ecommerce.json results/curation

For each split and seed, customers are split at random into a ranking half
(scores category risk) and an evaluation half (everything else).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import measure, views
from .data import load_open_ecommerce
from .run import binary_targets, limit_categories

LEVELS = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90]


def category_risk(share, targets, idx):
    """Largest |AUC - 0.5| across traits for each category's purchase share."""
    risk = np.zeros(share.shape[1])
    for y_all, mask in targets.values():
        m = np.zeros(len(y_all), bool)
        m[idx] = True
        m &= mask
        y = y_all[m]
        for c in range(share.shape[1]):
            risk[c] = max(risk[c], abs(measure.auc(y, share[m, c]) - 0.5))
    return risk


def one_run(p, s, cfg, sp, seed):
    tr_end, te_end = pd.Timestamp(sp["train_end"]), pd.Timestamp(sp["test_end"])
    tr = p[p.order_date <= tr_end]
    te = p[(p.order_date > tr_end) & (p.order_date <= te_end)]
    n = tr.groupby("user_id").size()
    users = n[n >= cfg["min_purchases"]].index.intersection(s.user_id)
    cats = sorted(p.category.unique())
    tr = tr[tr.user_id.isin(users)]
    Y = (views.history_matrix(te[te.user_id.isin(users)], users, cats) > 0).astype(int).to_numpy()
    counts = views.history_matrix(tr, users, cats)
    share = counts.div(counts.sum(axis=1).replace(0, 1), axis=0).to_numpy()
    sv = s.set_index("user_id").loc[users].reset_index()
    targets = binary_targets(sv, cfg["targets"])

    rng = np.random.default_rng(1000 + seed)
    perm = rng.permutation(len(users))
    rank_idx, ev = perm[: len(users) // 2], np.sort(perm[len(users) // 2:])
    risk = category_risk(share, targets, rank_idx)
    order = np.argsort(risk)                          # safest first

    full = views.encode(views.build("V3", tr, users, cats, tr_end,
                                    cls="category_affinity", g=3, k=10)).to_numpy(float)
    v1 = views.build("V1", tr, users, cats, tr_end).to_numpy(float)
    C = len(cats)
    configs = [("V0", 0.0, np.zeros((len(users), 0))), ("V1", 0.0, v1)]
    for lvl in LEVELS:
        keep = C - int(round(lvl * C))
        configs.append(("curated", lvl, full[:, np.sort(order[:keep])]))
        if lvl > 0:
            rnd = np.sort(rng.choice(C, keep, replace=False))
            configs.append(("random", lvl, full[:, rnd]))

    rows = []
    for kind, lvl, X in configs:
        Xe = X[ev]
        u = measure.utility(Xe, Y[ev], seed)
        best = max(np.nanmean(u[m]["ndcg"]) for m in u)
        tag = dict(split=sp["name"], seed=seed, list=kind, drop=lvl,
                   n_categories=X.shape[1], n_eval=len(ev))
        rows.append({**tag, "metric": "util_ndcg_best", "value": float(best)})
        for t, (y_all, mask) in targets.items():
            m = mask[ev]
            oof = measure.inference(Xe[m], y_all[ev][m], seed)
            a = max(measure.auc(y_all[ev][m], q) for q in oof.values())
            rows.append({**tag, "metric": f"auc_{t}", "value": float(a)})
    # record which categories were dropped first, for the paper's examples
    top_risky = [cats[i] for i in order[::-1][:15]]
    rows.append(dict(split=sp["name"], seed=seed, list="risk_rank", drop=0.0,
                     n_categories=C, n_eval=len(ev), metric="riskiest_15",
                     value="|".join(top_risky)))
    return rows


def main(cfg_path, out):
    cfg = json.load(open(cfg_path))
    os.makedirs(f"{out}/parts", exist_ok=True)
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=2)
    p, s = load_open_ecommerce(cfg["data"])
    p = limit_categories(p, cfg.get("top_categories"))
    t0 = time.time()

    def job(sp, sd):
        f = f"{out}/parts/{sp['name']}_seed{sd}.csv"
        if os.path.exists(f):
            return
        pd.DataFrame(one_run(p, s, cfg, sp, sd)).to_csv(f, index=False)
        print(f"done {sp['name']} seed={sd} {time.time() - t0:.0f}s", flush=True)

    Parallel(n_jobs=cfg.get("n_jobs", 1))(
        delayed(job)(sp, sd) for sp in cfg["splits"] for sd in cfg["seeds"])
    runs = pd.concat([pd.read_csv(f"{out}/parts/{f}") for f in sorted(os.listdir(f"{out}/parts"))])
    runs.to_csv(f"{out}/runs.csv", index=False)
    num = runs[runs.metric != "riskiest_15"].copy()
    num["value"] = num["value"].astype(float)
    rng = np.random.default_rng(0)
    summ = []
    for key, g in num.groupby(["list", "drop", "metric"]):
        v = g["value"].to_numpy()
        b = [rng.choice(v, len(v)).mean() for _ in range(cfg["n_boot"])]
        summ.append(dict(zip(["list", "drop", "metric"], key), mean=v.mean(),
                         lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), n_runs=len(v)))
    pd.DataFrame(summ).to_csv(f"{out}/summary.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
