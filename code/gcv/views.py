"""Views V0 to V3, built from the training window only.

V0  nothing about the customer
V1  raw history (here: per-category purchase indicators plus spend and recency
    detail, the most an agent could be handed)
V2  per-category purchase counts
V3  governed view: one attribute class, tiered at granularity g, with any
    tier value held by fewer than k users suppressed (set to "unknown")
"""
import numpy as np
import pandas as pd

CLASSES = ["category_affinity", "price_tier", "frequency_recency", "life_stage"]


def _tier(series, g):
    """Quantile tiers 1..g; zeros stay tier 0 (no signal)."""
    out = pd.Series(0, index=series.index, dtype=int)
    nz = series > 0
    if nz.sum() == 0:
        return out
    ranks = series[nz].rank(pct=True, method="average")
    out[nz] = np.ceil(ranks * g).clip(1, g).astype(int)
    return out


def _suppress(df, k):
    """Replace tier values held by fewer than k users with -1 (unknown)."""
    df = df.copy()
    for c in df.columns:
        counts = df[c].map(df[c].value_counts())
        df.loc[counts < k, c] = -1
    return df


def history_matrix(purchases, users, categories):
    m = (purchases.groupby(["user_id", "category"]).size()
         .unstack(fill_value=0).reindex(index=users, columns=categories,
                                        fill_value=0))
    return m


def build(view, purchases, users, categories, ref_date, cls=None, g=3, k=10,
          life_stage_categories=None):
    """Return a numeric feature frame (one row per user) for a view."""
    counts = history_matrix(purchases, users, categories)
    if view == "V0":
        return pd.DataFrame(index=counts.index)
    if view == "V2":
        return counts.astype(float)
    if view == "V1":
        spend = (purchases.assign(s=purchases.unit_price * purchases.quantity)
                 .groupby(["user_id", "category"])["s"].sum().unstack(fill_value=0)
                 .reindex(index=users, columns=categories, fill_value=0))
        age_days = (ref_date - purchases["order_date"]).dt.days
        days = (purchases.assign(age=age_days)
                .groupby(["user_id", "category"])["age"].min().unstack()
                .reindex(index=users, columns=categories).fillna(9999))
        return pd.concat([counts.add_prefix("n_"), spend.add_prefix("s_"),
                          days.add_prefix("d_")], axis=1).astype(float)
    if view != "V3":
        raise ValueError(view)

    if cls == "category_affinity":
        share = counts.div(counts.sum(axis=1).replace(0, 1), axis=0)
        tiers = share.apply(lambda c: _tier(c, g))
    elif cls == "price_tier":
        p = purchases.groupby("user_id")["unit_price"].median().reindex(users)
        tiers = pd.DataFrame({"price": _tier(p.fillna(0), g)})
    elif cls == "frequency_recency":
        n = purchases.groupby("user_id").size().reindex(users, fill_value=0)
        last = purchases.groupby("user_id")["order_date"].max().reindex(users)
        rec = (ref_date - last).dt.days.fillna(9999)
        tiers = pd.DataFrame({"freq": _tier(n, g),
                              "recency": _tier(rec.max() - rec + 1, g)})
    elif cls == "life_stage":
        # A derived flag: bought in life-stage categories in the last 365 days.
        # Granularity sets how many intensity levels the flag carries.
        lsc = life_stage_categories or []
        recent = purchases[(ref_date - purchases.order_date).dt.days <= 365]
        hits = (recent[recent.category.isin(lsc)].groupby("user_id").size()
                .reindex(users, fill_value=0))
        tiers = pd.DataFrame({"life_stage": _tier(hits, g - 1) if g > 2
                              else (hits > 0).astype(int)})
    else:
        raise ValueError(cls)
    tiers.index = users
    return _suppress(tiers, k).astype(float)


def encode(frame):
    """Tiers are ordered by construction (quantiles), so keep them as numbers.

    Suppressed values (-1) become missing (NaN). The boosting attacker handles
    missing values natively; other models get a filled copy plus one
    missing-indicator column per affected feature (measure.dense).
    """
    return frame.replace(-1, np.nan).astype(float)


one_hot = encode  # kept for older scripts
