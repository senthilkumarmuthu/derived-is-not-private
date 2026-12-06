"""Utility, inference leakage, reconstruction and breach measures."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def dense(X):
    """Fill missing values with 0 and add one indicator per column that has any."""
    X = np.asarray(X, dtype=float)
    if X.size == 0:
        return X
    miss = np.isnan(X)
    cols = miss.any(axis=0)
    return np.hstack([np.nan_to_num(X, nan=0.0), miss[:, cols].astype(float)])


# ---------- utility (category-level next-period recommendation) ----------

def _rank_metrics(scores, truth, at=10):
    """Hit rate, recall and NDCG at `at`, per user. truth is 0/1."""
    top = np.argsort(-scores, axis=1)[:, :at]
    rel = np.take_along_axis(truth, top, axis=1)
    hits = rel.sum(axis=1)
    n_true = truth.sum(axis=1)
    disc = 1 / np.log2(np.arange(2, at + 2))
    dcg = (rel * disc).sum(axis=1)
    ideal = np.array([disc[:min(int(t), at)].sum() for t in n_true])
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "hit": (hits > 0).astype(float),
            "recall": np.where(n_true > 0, hits / np.maximum(n_true, 1), np.nan),
            "ndcg": np.where(ideal > 0, dcg / np.where(ideal > 0, ideal, 1), np.nan),
        }


def utility(X, Y, seed, at=10, folds=5):
    """Per-user metrics for each recommender, out of fold.

    X: view features (n_users x d), Y: 0/1 test-period purchases (n x C).
    Recommenders: popularity, user kNN in view space, linear (ridge).
    """
    X = dense(X)
    n = Y.shape[0]
    out = {m: {k: np.full(n, np.nan) for k in ("hit", "recall", "ndcg")}
           for m in ("popularity", "knn", "linear")}
    kf = KFold(folds, shuffle=True, random_state=seed)
    for tr, te in kf.split(np.zeros(n)):
        pop = Y[tr].mean(axis=0)
        preds = {"popularity": np.tile(pop, (len(te), 1))}
        if X.shape[1] > 0:
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            nn = NearestNeighbors(n_neighbors=min(50, len(tr))).fit(Xtr)
            _, idx = nn.kneighbors(Xte)
            preds["knn"] = Y[tr][idx].mean(axis=1) + 1e-6 * pop
            preds["linear"] = Ridge(alpha=10.0).fit(Xtr, Y[tr]).predict(Xte) + 1e-6 * pop
        else:
            preds["knn"] = preds["linear"] = preds["popularity"]
        for m, s in preds.items():
            r = _rank_metrics(s, Y[te], at)
            for k in r:
                out[m][k][te] = r[k]
    return out


# ---------- inference leakage ----------

def inference(X, y, seed, folds=5):
    """Out-of-fold attacker scores for a binary target.

    Returns {attacker: oof probability array}. With no features, the attacker
    can only guess the base rate, which gives AUC 0.5.
    """
    y = np.asarray(y)
    oof = {"logistic": np.full(len(y), np.nan), "boosting": np.full(len(y), np.nan)}
    if X.shape[1] == 0 or len(np.unique(y)) < 2:
        for a in oof:
            oof[a][:] = y.mean()
        return oof
    Xd = dense(X)
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(Xd[tr])
        lr = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Xd[tr]), y[tr])
        oof["logistic"][te] = lr.predict_proba(sc.transform(Xd[te]))[:, 1]
        hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                             early_stopping=True, validation_fraction=0.15,
                                             n_iter_no_change=15,
                                             random_state=seed).fit(X[tr], y[tr])
        oof["boosting"][te] = hgb.predict_proba(X[te])[:, 1]
    return oof


def auc(y, p):
    y = np.asarray(y)
    if len(np.unique(y)) < 2 or np.allclose(p, p[0]):
        return 0.5
    return roc_auc_score(y, p)


# ---------- reconstruction of the purchased category set ----------

def reconstruction(X, H, seed, folds=5):
    """Recover which categories each user bought (training window) from X.

    H: 0/1 matrix of categories bought. Returns micro precision and recall.
    """
    X = dense(X)
    n, C = H.shape
    pred = np.zeros_like(H)
    if X.shape[1] == 0:
        pred[:] = (H.mean(axis=0) >= 0.5).astype(int)
    else:
        kf = KFold(folds, shuffle=True, random_state=seed)
        for tr, te in kf.split(np.zeros(n)):
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            for c in range(C):
                yc = H[tr, c]
                if yc.min() == yc.max():
                    pred[te, c] = yc[0]
                    continue
                m = LogisticRegression(max_iter=1000).fit(Xtr, yc)
                pred[te, c] = (m.predict_proba(Xte)[:, 1] >= 0.5).astype(int)
    tp = (pred & H).sum()
    prec = tp / max(pred.sum(), 1)
    rec = tp / max(H.sum(), 1)
    return float(prec), float(rec)


# ---------- uncertainty ----------

def bootstrap_ci(values, n_boot=1000, seed=0, stat=np.nanmean):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.choice(v, len(v))) for _ in range(n_boot)])
    return float(stat(v)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def bootstrap_auc(y, p, n_boot=1000, seed=0):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    point = auc(y, p)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        boots.append(auc(y[i], p[i]))
    return float(point), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
