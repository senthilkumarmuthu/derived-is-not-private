"""Run the full grid and write results.

    python -m gcv.run --config configs/synthetic_quick.json --out results/synthetic

Writes:
  runs.csv     one row per (split, seed, view config, metric)
  summary.csv  mean and 95% bootstrap interval over runs, per view config
  verdicts.csv pass or fail on the locked thresholds (T1, T2)
  config.json  the exact configuration used
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per job; parallelism comes from n_jobs
import argparse
import json
import time

import numpy as np
import pandas as pd

from . import measure, synth, views
from .data import load_open_ecommerce, load_hm


def binary_targets(survey, spec):
    """Turn survey fields into 0/1 targets, as fixed in the config.

    Returns {name: (y, mask)}. Rows whose answer is listed under "exclude"
    (for example "Prefer not to say") are left out of that target only.
    "contains_any" matches multi-select answers such as life changes.
    """
    t = {}
    for name, rule in spec.items():
        col = survey[rule["column"]]
        mask = ~col.isin(rule.get("exclude", [])).to_numpy()
        if "in" in rule:
            y = col.isin(rule["in"])
        elif "ge" in rule:
            y = pd.to_numeric(col, errors="coerce") >= rule["ge"]
        elif "eq" in rule:
            y = col == rule["eq"]
        elif "contains_any" in rule:
            s = col.fillna("").astype(str)
            y = s.apply(lambda v: any(x in v for x in rule["contains_any"]))
        else:
            raise ValueError(rule)
        t[name] = (y.astype(int).to_numpy(), mask)
    return t


def limit_categories(purchases, top_n):
    """Keep the top_n most frequent categories; fold the rest into OTHER."""
    if not top_n:
        return purchases
    keep = set(purchases.category.value_counts().index[:top_n])
    p = purchases.copy()
    p.loc[~p.category.isin(keep), "category"] = "OTHER"
    return p


def view_grid(cfg):
    grid = [("V0", None, None, None), ("V1", None, None, None), ("V2", None, None, None)]
    for cls in cfg["classes"]:
        for g in cfg["granularity"]:
            for k in cfg["k"]:
                grid.append(("V3", cls, g, k))
    return grid


def one_run(purchases, survey, cfg, split, seed):
    train_end = pd.Timestamp(split["train_end"])
    test_end = pd.Timestamp(split["test_end"])
    tr = purchases[purchases.order_date <= train_end]
    te = purchases[(purchases.order_date > train_end) & (purchases.order_date <= test_end)]

    active = tr.groupby("user_id").size()
    users = active[active >= cfg["min_purchases"]].index
    users = users.intersection(survey.user_id)
    cats = sorted(purchases.category.unique())
    tr = tr[tr.user_id.isin(users)]

    Y = (views.history_matrix(te[te.user_id.isin(users)], users, cats) > 0).astype(int).to_numpy()
    H = (views.history_matrix(tr, users, cats) > 0).astype(int).to_numpy()
    sv = survey.set_index("user_id").loc[users].reset_index()
    targets = binary_targets(sv, cfg["targets"])

    rows = []
    v1_auc = {}
    for view, cls, g, k in view_grid(cfg):
        X = views.build(view, tr, users, cats, train_end, cls=cls, g=g or 3, k=k or 1,
                        life_stage_categories=cfg.get("life_stage_categories"))
        if view == "V3":
            X = views.encode(X)
        Xn = X.to_numpy(dtype=float)
        tag = dict(split=split["name"], seed=seed, view=view, cls=cls or "", g=g or "",
                   k=k or "", n_users=len(users), n_features=Xn.shape[1])

        util = measure.utility(Xn, Y, seed)
        best = max(util, key=lambda m: np.nanmean(util[m]["ndcg"]))
        for m in util:
            for metric, vals in util[m].items():
                rows.append({**tag, "metric": f"util_{metric}", "model": m,
                             "value": float(np.nanmean(vals))})
        rows.append({**tag, "metric": "util_ndcg_best", "model": best,
                     "value": float(np.nanmean(util[best]["ndcg"]))})

        for tname, (y_all, mask) in targets.items():
            y = y_all[mask]
            oof = measure.inference(Xn[mask], y, seed)
            aucs = {a: measure.auc(y, p) for a, p in oof.items()}
            a_best = max(aucs, key=aucs.get)
            rows.append({**tag, "metric": f"auc_{tname}", "model": a_best,
                         "value": aucs[a_best]})
            if view == "V1":
                v1_auc[tname] = aucs[a_best]

        top = cfg.get("recon_top_categories")
        Hr = H[:, np.argsort(-H.sum(axis=0))[:top]] if top else H
        prec, rec = measure.reconstruction(Xn, Hr, seed)
        rows.append({**tag, "metric": "recon_precision", "model": "logistic", "value": prec})
        rows.append({**tag, "metric": "recon_recall", "model": "logistic", "value": rec})

    # Breach: a stored customer-to-product index gives the attacker H itself.
    rows.append(dict(split=split["name"], seed=seed, view="stored_index", cls="", g="", k="",
                     n_users=len(users), n_features=H.shape[1], metric="recon_precision",
                     model="exact", value=1.0))
    rows.append(dict(split=split["name"], seed=seed, view="stored_index", cls="", g="", k="",
                     n_users=len(users), n_features=H.shape[1], metric="recon_recall",
                     model="exact", value=1.0))
    return rows


def summarize(runs, n_boot, seed=0):
    keys = ["view", "cls", "g", "k", "metric"]
    out = []
    rng = np.random.default_rng(seed)
    for key, grp in runs.groupby(keys, dropna=False):
        v = grp["value"].to_numpy(dtype=float)
        boots = [np.mean(rng.choice(v, len(v))) for _ in range(n_boot)] if len(v) > 1 else [v[0]]
        out.append(dict(zip(keys, key), mean=float(np.mean(v)),
                        lo=float(np.percentile(boots, 2.5)),
                        hi=float(np.percentile(boots, 97.5)), n_runs=len(v)))
    return pd.DataFrame(out)


def verdicts(summary, cfg):
    th = cfg["thresholds"]
    summary = summary.copy()
    for c in ("cls", "g", "k"):
        summary[c] = summary[c].astype(str).replace("nan", "")
    s = summary.set_index(["view", "cls", "g", "k", "metric"])["mean"]
    v1_util = s[("V1", "", "", "", "util_ndcg_best")]
    targets = list(cfg["targets"])
    rows = []
    v3 = summary[(summary.view == "V3") & (summary.metric == "util_ndcg_best")]
    for r in v3.itertuples():
        util_ratio = r.mean / v1_util if v1_util > 0 else np.nan
        t1 = util_ratio >= th["T1_util_ratio"]
        t2_all = True
        detail = {}
        for t in targets:
            a3 = s[("V3", r.cls, r.g, r.k, f"auc_{t}")]
            a1 = s[("V1", "", "", "", f"auc_{t}")]
            removed = (a1 - a3) / (a1 - 0.5) if a1 > 0.5 else np.nan
            ok = (a3 <= th["T2_auc_max"]) or (removed >= th["T2_removed_frac"])
            detail[f"auc_{t}"] = round(a3, 3)
            detail[f"T2_{t}"] = bool(ok)
            t2_all &= bool(ok)
        rows.append(dict(cls=r.cls, g=r.g, k=r.k, util_ratio=round(util_ratio, 3),
                         T1=bool(t1), T2_all_targets=t2_all, **detail))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    if cfg["data"]["source"] == "synthetic":
        purchases, survey = synth.make(**cfg["data"].get("params", {}))
    elif cfg["data"]["source"] == "open_ecommerce":
        purchases, survey = load_open_ecommerce(cfg["data"])
    elif cfg["data"]["source"] == "hm":
        purchases, survey = load_hm(cfg["data"])
    else:
        raise ValueError(cfg["data"]["source"])
    purchases = limit_categories(purchases, cfg.get("top_categories"))

    from joblib import Parallel, delayed
    t0 = time.time()
    jobs = [(sp, sd) for sp in cfg["splits"] for sd in cfg["seeds"]]
    parts_dir = os.path.join(args.out, "parts")
    os.makedirs(parts_dir, exist_ok=True)

    def job(sp, sd):
        f = os.path.join(parts_dir, f"{sp['name']}_seed{sd}.csv")
        if os.path.exists(f):            # resume after an interruption
            return
        pd.DataFrame(one_run(purchases, survey, cfg, sp, sd)).to_csv(f, index=False)
        print(f"done split={sp['name']} seed={sd} elapsed={time.time() - t0:.0f}s", flush=True)

    Parallel(n_jobs=cfg.get("n_jobs", 1))(delayed(job)(sp, sd) for sp, sd in jobs)
    runs = pd.concat([pd.read_csv(os.path.join(parts_dir, f"{sp['name']}_seed{sd}.csv"),
                                  keep_default_na=False, na_values=[""])
                      for sp, sd in jobs], ignore_index=True)
    for c in ("cls", "g", "k"):
        runs[c] = runs[c].fillna("").astype(str).str.replace(r"\.0$", "", regex=True)
    runs.to_csv(os.path.join(args.out, "runs.csv"), index=False)
    summary = summarize(runs, cfg["n_boot"])
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    verdicts(summary, cfg).to_csv(os.path.join(args.out, "verdicts.csv"), index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
