"""Two post hoc checks (added December 2026, after Addendum R).

1. Own-top baseline: rank each customer's categories by how often they bought
   them in the training window (popularity breaks ties and fills the rest).
   This is the personalization ceiling a merchant gets with no model at all.
2. Label budget: the attacker sees labels for only n training customers per
   outer fold (n = 100, 300, 1000, all), attacker chosen by inner CV on those
   n only. Shows how much leakage depends on the attacker's labelled data.

    python3 -m gcv.checks_dec --config configs/revision_open_ecommerce.json --out results/checks_dec
"""
import argparse, json, os, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold

from . import views
from .data import load_open_ecommerce
from .run import binary_targets, limit_categories
from .revision import (OTHER, build_views, _ndcg_both, _fit_predict, _safe_auc, tpr_at_fpr,
                       ATTACKERS, dense)

BUDGETS = (100, 300, 1000, None)          # None = all training customers
VIEWS = ("V1_raw_history", "AFF3_full_affinity", "TOP10_categories", "DEPTTOP3_departments")


def own_top(H_counts, Y, Hb, other_col, pop):
    s = H_counts + 1e-6 * pop
    return _ndcg_both(s, Y, Hb, other_col)


def budget_attack(X, y, n, seed, folds=5, inner=3):
    Xd, Xr = dense(X), np.asarray(X, dtype=float)
    p_out = np.full(len(y), np.nan)
    rng = np.random.default_rng(seed)
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(Xd, y):
        if n is not None and n < len(tr):
            # stratified subsample of the training customers
            pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
            k = max(2, int(round(n * len(pos) / len(tr))))
            tr = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, n - k, replace=False)])
        isc = {a: [] for a in ATTACKERS}
        for itr, ite in StratifiedKFold(inner, shuffle=True, random_state=seed + 100).split(Xd[tr], y[tr]):
            i_tr, i_te = tr[itr], tr[ite]
            for a in ATTACKERS:
                isc[a].append(_safe_auc(y[i_te], _fit_predict(a, Xd[i_tr], y[i_tr], Xd[i_te], Xr[i_tr], Xr[i_te], seed)))
        best = max(ATTACKERS, key=lambda a: np.mean(isc[a]))
        p_out[te] = _fit_predict(best, Xd[tr], y[tr], Xd[te], Xr[tr], Xr[te], seed)
    return p_out


def one(purchases, survey, cfg, split, seed, out):
    name = f"{split['name']}_seed{seed}.csv"
    if os.path.exists(os.path.join(out, name)):
        return
    rng = np.random.default_rng(cfg["revision"]["noise_seed"] + 1000 * seed + int(split["name"].strip("s") or 0))
    train_end, test_end = pd.Timestamp(split["train_end"]), pd.Timestamp(split["test_end"])
    tr = purchases[purchases.order_date <= train_end]
    te = purchases[(purchases.order_date > train_end) & (purchases.order_date <= test_end)]
    act = tr.groupby("user_id").size()
    users = act[act >= cfg["min_purchases"]].index.intersection(survey.user_id)
    cats = sorted(purchases.category.unique())
    tr = tr[tr.user_id.isin(users)]
    Y = (views.history_matrix(te[te.user_id.isin(users)], users, cats) > 0).astype(int).to_numpy()
    Hc = views.history_matrix(tr, users, cats).to_numpy(dtype=float)
    Hb = Hc > 0
    other_col = cats.index(OTHER) if OTHER in cats else None
    rows = []
    # 1. own-top baseline vs popularity, out of fold popularity like the main study
    from sklearn.model_selection import KFold
    a_own, a_pop = np.full(len(users), np.nan), np.full(len(users), np.nan)
    n_own, n_pop = a_own.copy(), a_pop.copy()
    for ftr, fte in KFold(5, shuffle=True, random_state=seed).split(np.zeros(len(users))):
        pop = Y[ftr].mean(axis=0)
        a_own[fte], n_own[fte] = own_top(Hc[fte], Y[fte], Hb[fte], other_col, pop)
        a_pop[fte], n_pop[fte] = _ndcg_both(np.tile(pop, (len(fte), 1)), Y[fte], Hb[fte], other_col)
    for m, a, b in (("own_top", a_own, n_own), ("popularity", a_pop, n_pop)):
        rows.append(dict(split=split["name"], seed=seed, check="utility", view="baseline", model=m,
                         metric="ndcg_all", n=-1, value=float(np.nanmean(a))))
        rows.append(dict(split=split["name"], seed=seed, check="utility", view="baseline", model=m,
                         metric="ndcg_new", n=-1, value=float(np.nanmean(b))))
    # 2. label budget
    sv = survey.set_index("user_id").loc[users].reset_index()
    targets = binary_targets(sv, cfg["targets"])
    cfg2 = dict(cfg); cfg2["revision"] = dict(cfg["revision"], only_views=list(VIEWS),
                                               rr_eps_affinity=[], rr_eps_top=[], laplace_eps=[])
    vs, _ = build_views(tr, users, cats, train_end, cfg2, rng)
    for v in VIEWS:
        X = vs[v].to_numpy(dtype=float)
        for t, (y_all, mask) in targets.items():
            y = y_all[mask]
            for n in BUDGETS:
                p = budget_attack(X[mask], y, n, seed)
                for metric, val in (("auc", _safe_auc(y, p)), ("tpr_at_1fpr", tpr_at_fpr(y, p, 0.01))):
                    rows.append(dict(split=split["name"], seed=seed, check="budget", view=v, model="selected",
                                     metric=f"{metric}__{t}", n=-1 if n is None else n, value=float(val)))
    pd.DataFrame(rows).to_csv(os.path.join(out, name), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    cfg["departments"] = json.load(open(cfg["departments_file"]))
    os.makedirs(a.out, exist_ok=True)
    if cfg["data"]["source"] == "synthetic":
        from . import synth
        purchases, survey = synth.make(**cfg["data"].get("params", {}))
    else:
        purchases, survey = load_open_ecommerce(cfg["data"])
    purchases = limit_categories(purchases, cfg.get("top_categories"))
    seeds = [int(s) for s in a.seeds.split(",")]
    from joblib import Parallel, delayed
    t0 = time.time()
    def job(sp, sd):
        one(purchases, survey, cfg, sp, sd, a.out)
        print(f"done {sp['name']} seed {sd} {time.time() - t0:.0f}s", flush=True)
    Parallel(n_jobs=cfg.get("n_jobs", 1))(delayed(job)(sp, sd) for sp in cfg["splits"] for sd in seeds)
    print("all done:", a.out)


if __name__ == "__main__":
    main()
