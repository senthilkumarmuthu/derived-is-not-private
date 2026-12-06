"""Synthetic data with the same schema as Open e-commerce 1.0.

Used only to test the pipeline end to end. Nothing here is a result.

purchases: user_id, order_date, unit_price, quantity, category
survey:    user_id, age_band, income_band, household_size, gender, had_child

Hidden attributes shift category and price preferences, so an attacker has
something real to find. The effect sizes are arbitrary test settings.
"""
import numpy as np
import pandas as pd

AGE_BANDS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
INCOME_BANDS = ["<25k", "25-50k", "50-75k", "75-100k", "100-150k", "150k+"]


def make(n_users=2000, n_categories=40, start="2018-01-01", end="2022-12-31",
         seed=0):
    rng = np.random.default_rng(seed)
    cats = [f"cat_{i:03d}" if n_categories > 100 else f"cat_{i:02d}" for i in range(n_categories)]
    baby = set(cats[:3])          # categories tied to having a child
    luxury = set(cats[3:6])       # categories tied to income
    young = set(cats[6:9])        # categories tied to age

    users = pd.DataFrame({"user_id": np.arange(n_users)})
    users["age_idx"] = rng.integers(0, 6, n_users)
    users["income_idx"] = np.clip(
        users["age_idx"] // 2 + rng.integers(0, 4, n_users), 0, 5)
    users["household_size"] = rng.choice([1, 2, 3, 4], n_users,
                                         p=[0.25, 0.35, 0.2, 0.2])
    users["gender"] = rng.choice(["female", "male"], n_users)
    p_child = np.where(users["household_size"] >= 3, 0.25, 0.04)
    users["had_child"] = rng.random(n_users) < p_child

    base = rng.dirichlet(np.ones(n_categories) * 0.5)
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    span_days = (t1 - t0).days
    rows = []
    for u in users.itertuples(index=False):
        w = base.copy() * rng.lognormal(0, 1.5, n_categories)
        for j, c in enumerate(cats):
            if c in baby and u.had_child:
                w[j] *= 8
            if c in luxury:
                w[j] *= 1 + 0.6 * u.income_idx
            if c in young:
                w[j] *= 3 if u.age_idx <= 1 else 0.5
            if u.gender == "female" and j % 7 == 0:
                w[j] *= 2
        w /= w.sum()
        n = max(5, int(rng.lognormal(3.6, 0.7)))
        cj = rng.choice(n_categories, n, p=w)
        days = np.sort(rng.integers(0, span_days, n))
        price_scale = 8 * (1 + 0.35 * u.income_idx)
        prices = np.round(rng.lognormal(np.log(price_scale), 0.7, n), 2)
        for c, d, p in zip(cj, days, prices):
            rows.append((u.user_id, t0 + pd.Timedelta(days=int(d)), p,
                         int(rng.integers(1, 3)), cats[c]))
    purchases = pd.DataFrame(rows, columns=["user_id", "order_date",
                                            "unit_price", "quantity",
                                            "category"])
    survey = pd.DataFrame({
        "user_id": users["user_id"],
        "age_band": [AGE_BANDS[i] for i in users["age_idx"]],
        "income_band": [INCOME_BANDS[i] for i in users["income_idx"]],
        "household_size": users["household_size"],
        "gender": users["gender"],
        "had_child": users["had_child"].astype(int),
    })
    return purchases, survey
