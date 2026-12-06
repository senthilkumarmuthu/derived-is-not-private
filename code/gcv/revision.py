"""Revision study (Addendum R): realistic views, defences, per-model and nested
selection, low-false-positive-rate metrics and customer-level uncertainty.

    python -m gcv.revision --config configs/revision_open_ecommerce.json --out results/revision

Writes, per run (split x seed), into <out>/parts/:
  <split>_seed<seed>.csv   point metrics for every view, model and trait
  <split>_seed<seed>.npz   per-customer predictions and utility scores, for the
                           customer-level bootstrap in gcv.revision_summary
The main study (gcv.run) is unchanged.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from . import synth, views
from .data import load_open_ecommerce, load_hm
from .run import binary_targets, limit_categories
from .measure import dense, _rank_metrics

OTHER = "OTHER"


# ---------------------------------------------------------------- views

def _tier_frame(share, g):
    return share.apply(lambda c: views._tier(c, g))


def _top_indicator(share, n):
    """1 for each customer's n largest-share categories, 0 elsewhere.

    0 means "not disclosed", not "not bought": nothing is said about the rest.
    """
    a = share.to_numpy()
    out = np.zeros_like(a)
    idx = np.argsort(-a, axis=1)[:, :n]
    rows = np.arange(a.shape[0])[:, None]
    out[rows, idx] = (np.take_along_axis(a, idx, axis=1) > 0).astype(float)
    return pd.DataFrame(out, index=share.index, columns=share.columns)


def _rr_kary(frame, eps, values, rng):
    """k-ary randomized response on every cell: keep the true value with
    probability e^eps / (e^eps + |values| - 1), else report one of the others
    uniformly. eps is per attribute (per category)."""
    a = frame.to_numpy().astype(int)
    m = len(values)
    p_keep = np.exp(eps) / (np.exp(eps) + m - 1)
    keep = rng.random(a.shape) < p_keep
    vals = np.asarray(values)
    pos = np.searchsorted(vals, a)
    shift = rng.integers(1, m, a.shape)
    other = vals[(pos + shift) % m]
    return pd.DataFrame(np.where(keep, a, other).astype(float),
                        index=frame.index, columns=frame.columns)


def _suppress_combinations(ind, k):
    """k-anonymity over the whole released combination: a customer whose set of
    disclosed categories is shared by fewer than k customers gets an empty view."""
    keys = pd.Series([tuple(np.flatnonzero(r)) for r in ind.to_numpy()], index=ind.index)
    counts = keys.map(keys.value_counts())
    out = ind.copy()
    out.loc[(counts < k).to_numpy()] = 0.0
    return out, float((counts < k).mean())


def _grr_top1(share, eps, rng):
    """Post-hoc (after Addendum R): generalized randomized response on the
    customer's single largest-share column. The top-1 label is a function of the
    whole record, so the released one-hot view is eps-LDP per customer."""
    a = share.to_numpy()
    m = a.shape[1]
    top = np.argmax(a, axis=1)
    p_keep = np.exp(eps) / (np.exp(eps) + m - 1)
    keep = rng.random(len(top)) < p_keep
    other = (top + rng.integers(1, m, len(top))) % m
    lab = np.where(keep, top, other)
    out = np.zeros_like(a)
    out[np.arange(len(lab)), lab] = 1.0
    return pd.DataFrame(out, index=share.index, columns=share.columns)


def _topics_like(share, n, p, rng):
    """Post-hoc: Topics-API-style release. The customer's n largest-share
    categories, each replaced by a uniformly random category with probability p.
    No formal guarantee."""
    a = share.to_numpy()
    m = a.shape[1]
    idx = np.argsort(-a, axis=1)[:, :n]
    has = np.take_along_axis(a, idx, axis=1) > 0
    swap = rng.random(idx.shape) < p
    idx = np.where(swap, rng.integers(0, m, idx.shape), idx)
    out = np.zeros_like(a)
    rows = np.repeat(np.arange(a.shape[0])[:, None], n, axis=1)
    out[rows[has | swap], idx[has | swap]] = 1.0
    return pd.DataFrame(out, index=share.index, columns=share.columns)


def build_views(tr, users, cats, ref_date, cfg, rng):
    """Return {view name: feature frame} for one run. Built from the training window only."""
    rv = cfg["revision"]
    counts = views.history_matrix(tr, users, cats)
    out = {
        "V0_popularity": pd.DataFrame(index=counts.index),
        "V1_raw_history": views.build("V1", tr, users, cats, ref_date),
        "AFF3_full_affinity": views.encode(views.build("V3", tr, users, cats, ref_date,
                                                       cls="category_affinity", g=3, k=10)),
        "PRICE3_price_tier": views.encode(views.build("V3", tr, users, cats, ref_date,
                                                      cls="price_tier", g=3, k=10)),
    }
    named = [c for c in cats if c != OTHER]
    share = counts.div(counts.sum(axis=1).replace(0, 1), axis=0)
    share_named = share[named]
    for n in rv["top_n"]:
        out[f"TOP{n}_categories"] = _top_indicator(share_named, n)

    dmap = cfg["departments"]
    dept_counts = counts[named].T.groupby(lambda c: dmap[c]).sum().T
    dshare = dept_counts.div(counts.sum(axis=1).replace(0, 1), axis=0)
    out["DEPT3_department_affinity"] = _tier_frame(dshare, 3).astype(float)
    dtop = _top_indicator(dshare, rv["dept_top_n"])
    out[f"DEPTTOP{rv['dept_top_n']}_departments"] = dtop
    supp_rate = {}
    for k in rv["combo_k"]:
        v, r = _suppress_combinations(dtop, k)
        out[f"DEPTTOP{rv['dept_top_n']}_comboK{k}"] = v
        supp_rate[f"DEPTTOP{rv['dept_top_n']}_comboK{k}"] = r

    aff_tiers = _tier_frame(share, 3)
    for e in rv["rr_eps_affinity"]:
        out[f"RR_AFF3_eps{e}"] = _rr_kary(aff_tiers, e, [0, 1, 2, 3], rng)
    top_base = _top_indicator(share_named, rv["rr_top_n"])
    for e in rv["rr_eps_top"]:
        out[f"RR_TOP{rv['rr_top_n']}_eps{e}"] = _rr_kary(top_base, e, [0, 1], rng)
    for e in rv["laplace_eps"]:
        noisy = share + rng.laplace(0.0, 1.0 / e, share.shape)
        out[f"LAP_AFF3_eps{e}"] = _tier_frame(noisy.clip(lower=0), 3).astype(float)
    for e in rv.get("grr_topdept_eps", []):
        out[f"GRR_TOPDEPT_eps{e}"] = _grr_top1(dshare, e, rng)
    for e in rv.get("grr_topcat_eps", []):
        out[f"GRR_TOPCAT_eps{e}"] = _grr_top1(share_named, e, rng)
    for e in rv.get("rr_depttop_eps_customer", []):
        # post hoc: binary randomized response on the 14 top-3 department flags; two customers
        # differ in at most 6 flags, so a per-flag eps of e/6 gives e per customer
        out[f"RR_DEPTTOP3_epsC{e}"] = _rr_kary(dtop, e / 6.0, [0, 1], rng)
    for pp in rv.get("topics_p", []):
        out[f"TOPICS5_p{pp}"] = _topics_like(share_named, 5, pp, rng)
    keep = rv.get("only_views")
    if keep:   # exploratory runs: keep the references plus the listed views only
        out = {k: v for k, v in out.items()
               if k in ("V0_popularity", "V1_raw_history", "AFF3_full_affinity") or k in keep}
    return out, supp_rate


# ---------------------------------------------------------------- utility

MODELS = ("popularity", "knn", "linear")


def _rec_scores(model, Xtr, Ytr, Xte):
    pop = Ytr.mean(axis=0)
    if model == "popularity" or Xtr.shape[1] == 0:
        return np.tile(pop, (Xte.shape[0], 1))
    sc = StandardScaler().fit(Xtr)
    a, b = sc.transform(Xtr), sc.transform(Xte)
    if model == "knn":
        nn = NearestNeighbors(n_neighbors=min(50, len(a))).fit(a)
        _, idx = nn.kneighbors(b)
        return Ytr[idx].mean(axis=1) + 1e-6 * pop
    return Ridge(alpha=10.0).fit(a, Ytr).predict(b) + 1e-6 * pop


def _ndcg_both(scores, Y, Hmask, other_col, at=10):
    """NDCG on all categories, and on new categories only (not bought in the
    training window, OTHER excluded)."""
    ndcg_all = _rank_metrics(scores, Y, at)["ndcg"]
    s = scores.copy()
    s[Hmask] = -np.inf
    Ynew = (Y.astype(bool) & ~Hmask).astype(int)
    if other_col is not None:
        s[:, other_col] = -np.inf
        Ynew[:, other_col] = 0
    ndcg_new = _rank_metrics(s, Ynew, at)["ndcg"]
    return ndcg_all, ndcg_new


def utility(X, Y, H, other_col, seed, folds=5, inner=3):
    """Out-of-fold per-customer NDCG (all and new categories) for every
    recommender, plus a 'selected' recommender chosen on the outer-training
    customers only (inner cross-validation), separately for each utility measure."""
    X = dense(X)
    n = Y.shape[0]
    Hb = H.astype(bool)
    res = {m: {"all": np.full(n, np.nan), "new": np.full(n, np.nan)} for m in MODELS}
    res["selected"] = {"all": np.full(n, np.nan), "new": np.full(n, np.nan)}
    chosen = {"all": [], "new": []}
    kf = KFold(folds, shuffle=True, random_state=seed)
    for tr, te in kf.split(np.zeros(n)):
        for m in MODELS:
            s = _rec_scores(m, X[tr], Y[tr], X[te])
            a, b = _ndcg_both(s, Y[te], Hb[te], other_col)
            res[m]["all"][te], res[m]["new"][te] = a, b
        inner_score = {m: {"all": [], "new": []} for m in MODELS}
        ikf = KFold(inner, shuffle=True, random_state=seed + 100)
        for itr, ite in ikf.split(tr):
            i_tr, i_te = tr[itr], tr[ite]
            for m in MODELS:
                s = _rec_scores(m, X[i_tr], Y[i_tr], X[i_te])
                a, b = _ndcg_both(s, Y[i_te], Hb[i_te], other_col)
                inner_score[m]["all"].append(np.nanmean(a))
                inner_score[m]["new"].append(np.nanmean(b))
        for u in ("all", "new"):
            best = max(MODELS, key=lambda m: np.mean(inner_score[m][u]))
            res["selected"][u][te] = res[best][u][te]
            chosen[u].append(best)
    return res, chosen


# ---------------------------------------------------------------- leakage

ATTACKERS = ("logistic", "boosting")


def _fit_predict(a, Xtr, ytr, Xte, Xtr_raw, Xte_raw, seed):
    if a == "logistic":
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Xtr), ytr)
        return lr.predict_proba(sc.transform(Xte))[:, 1]
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, early_stopping=True,
                                         validation_fraction=0.15, n_iter_no_change=15,
                                         random_state=seed).fit(Xtr_raw, ytr)
    return hgb.predict_proba(Xte_raw)[:, 1]


def _safe_auc(y, p):
    if len(np.unique(y)) < 2 or np.allclose(p, p[0]):
        return 0.5
    return roc_auc_score(y, p)


def tpr_at_fpr(y, p, fpr_target):
    if len(np.unique(y)) < 2 or np.allclose(p, p[0]):
        return fpr_target
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(fpr_target, fpr, tpr))


def inference(X, y, seed, folds=5, inner=3):
    """Out-of-fold probabilities for each attacker, plus a 'selected' attacker
    chosen per outer fold by inner cross-validated AUC on the outer-training
    customers only."""
    y = np.asarray(y)
    n = len(y)
    oof = {a: np.full(n, np.nan) for a in ATTACKERS + ("selected",)}
    chosen = []
    if X.shape[1] == 0 or len(np.unique(y)) < 2:
        for a in oof:
            oof[a][:] = y.mean()
        return oof, ["none"]
    Xd, Xr = dense(X), np.asarray(X, dtype=float)
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(Xd, y):
        for a in ATTACKERS:
            oof[a][te] = _fit_predict(a, Xd[tr], y[tr], Xd[te], Xr[tr], Xr[te], seed)
        isc = {a: [] for a in ATTACKERS}
        iskf = StratifiedKFold(inner, shuffle=True, random_state=seed + 100)
        for itr, ite in iskf.split(Xd[tr], y[tr]):
            i_tr, i_te = tr[itr], tr[ite]
            for a in ATTACKERS:
                p = _fit_predict(a, Xd[i_tr], y[i_tr], Xd[i_te], Xr[i_tr], Xr[i_te], seed)
                isc[a].append(_safe_auc(y[i_te], p))
        best = max(ATTACKERS, key=lambda a: np.mean(isc[a]))
        oof["selected"][te] = oof[best][te]
        chosen.append(best)
    return oof, chosen


# ---------------------------------------------------------------- one run

def one_run(purchases, survey, cfg, split, seed, parts_dir):
    rng = np.random.default_rng(cfg["revision"]["noise_seed"] + 1000 * seed
                                + int("".join(ch for ch in split["name"] if ch.isdigit()) or 0))
    train_end = pd.Timestamp(split["train_end"])
    test_end = pd.Timestamp(split["test_end"])
    tr = purchases[purchases.order_date <= train_end]
    te = purchases[(purchases.order_date > train_end) & (purchases.order_date <= test_end)]
    active = tr.groupby("user_id").size()
    users = active[active >= cfg["min_purchases"]].index.intersection(survey.user_id)
    cats = sorted(purchases.category.unique())
    tr = tr[tr.user_id.isin(users)]
    Y = (views.history_matrix(te[te.user_id.isin(users)], users, cats) > 0).astype(int).to_numpy()
    H = (views.history_matrix(tr, users, cats) > 0).astype(int).to_numpy()
    other_col = cats.index(OTHER) if OTHER in cats else None
    sv = survey.set_index("user_id").loc[users].reset_index()
    targets = binary_targets(sv, cfg["targets"])

    vs, supp = build_views(tr, users, cats, train_end, cfg, rng)
    rows, arrays = [], {"user_id": np.asarray(users).astype(str)}
    for tname, (y_all, mask) in targets.items():
        arrays[f"y__{tname}"] = np.where(mask, y_all, -1).astype(np.int8)
    for vname, X in vs.items():
        Xn = X.to_numpy(dtype=float)
        tag = dict(split=split["name"], seed=seed, view=vname, n_users=len(users),
                   n_features=Xn.shape[1], suppressed=supp.get(vname, ""))
        util, uchosen = utility(Xn, Y, H, other_col, seed)
        for m, d in util.items():
            for u, vals in d.items():
                rows.append({**tag, "metric": f"ndcg_{u}", "model": m,
                             "value": float(np.nanmean(vals)),
                             "chosen": "|".join(uchosen[u]) if m == "selected" else ""})
        arrays[f"ndcg_all__{vname}"] = util["selected"]["all"].astype(np.float32)
        arrays[f"ndcg_new__{vname}"] = util["selected"]["new"].astype(np.float32)
        for tname, (y_all, mask) in targets.items():
            y = y_all[mask]
            oof, achosen = inference(Xn[mask], y, seed)
            for a, p in oof.items():
                for metric, val in (("auc", _safe_auc(y, p)),
                                    ("tpr_at_1fpr", tpr_at_fpr(y, p, 0.01)),
                                    ("tpr_at_5fpr", tpr_at_fpr(y, p, 0.05))):
                    rows.append({**tag, "metric": f"{metric}__{tname}", "model": a,
                                 "value": float(val),
                                 "chosen": "|".join(achosen) if a == "selected" else ""})
            p_full = np.full(len(users), np.nan, dtype=np.float32)
            p_full[mask] = oof["selected"]
            arrays[f"p__{vname}__{tname}"] = p_full
    name = f"{split['name']}_seed{seed}"
    pd.DataFrame(rows).to_csv(os.path.join(parts_dir, name + ".csv"), index=False)
    np.savez_compressed(os.path.join(parts_dir, name + ".npz"), **arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    with open(cfg["departments_file"]) as f:
        cfg["departments"] = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    src = cfg["data"]["source"]
    if src == "synthetic":
        purchases, survey = synth.make(**cfg["data"].get("params", {}))
    elif src == "open_ecommerce":
        purchases, survey = load_open_ecommerce(cfg["data"])
    elif src == "hm":
        purchases, survey = load_hm(cfg["data"])
    else:
        raise ValueError(src)
    purchases = limit_categories(purchases, cfg.get("top_categories"))
    named = sorted(set(purchases.category) - {OTHER})
    missing = [c for c in named if c not in cfg["departments"]]
    if missing:
        raise ValueError(f"categories without a department: {missing[:10]} ...")

    from joblib import Parallel, delayed
    parts = os.path.join(args.out, "parts")
    os.makedirs(parts, exist_ok=True)
    t0 = time.time()
    jobs = [(sp, sd) for sp in cfg["splits"] for sd in cfg["seeds"]]

    def job(sp, sd):
        if os.path.exists(os.path.join(parts, f"{sp['name']}_seed{sd}.npz")):
            return
        one_run(purchases, survey, cfg, sp, sd, parts)
        print(f"done split={sp['name']} seed={sd} elapsed={time.time() - t0:.0f}s", flush=True)

    Parallel(n_jobs=cfg.get("n_jobs", 1))(delayed(job)(sp, sd) for sp, sd in jobs)
    print(f"all runs written to {parts}; next: python -m gcv.revision_summary {args.out}")


if __name__ == "__main__":
    main()
