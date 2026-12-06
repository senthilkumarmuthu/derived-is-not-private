"""Loader for Open e-commerce 1.0 (Berke et al., Scientific Data 2024).

Download the files yourself from Harvard Dataverse, DOI 10.7910/DVN/YGLYDY,
after reading and accepting its terms. Nothing here downloads data, and no data
is stored in this repository.

The column names below are the ones the dataset paper describes for the
purchases file. Survey column names must be checked against the dataset's
fields.csv and set in the config's "survey_columns" map before a real run.
"""
import pandas as pd

PURCHASE_COLUMNS = {
    "Order Date": "order_date",
    "Purchase Price Per Unit": "unit_price",
    "Quantity": "quantity",
    "Category": "category",
    "Survey ResponseID": "user_id",
}

# Fields the study never reads (analysis plan, "Excluded fields").
EXCLUDED_SURVEY_HINTS = ("sexual", "race", "hispanic", "cigarette", "marijuana",
                         "alcohol", "diabetes", "wheelchair")


def load_open_ecommerce(dcfg):
    p = pd.read_csv(dcfg["purchases_csv"], usecols=list(PURCHASE_COLUMNS))
    p = p.rename(columns=PURCHASE_COLUMNS)
    p["order_date"] = pd.to_datetime(p["order_date"], errors="coerce")
    p = p.dropna(subset=["order_date", "category", "user_id"])
    gift = dcfg.get("gift_card_categories", [])
    p = p[~p["category"].isin(gift)]

    s = pd.read_csv(dcfg["survey_csv"])
    keep = {src: dst for src, dst in dcfg["survey_columns"].items()}
    for src in keep:
        if any(h in src.lower() for h in EXCLUDED_SURVEY_HINTS):
            raise ValueError(f"survey column {src!r} is on the excluded list")
    s = s[list(keep)].rename(columns=keep)
    return p, s


def load_hm(dcfg):
    """Loader for H&M Personalized Fashion Recommendations (Kaggle).

    The Kaggle rules allow non-commercial academic research and forbid
    redistribution, so nothing here downloads or stores the data. The input is a
    compact copy the user made on their own machine: customer and article ids
    replaced by row numbers, articles replaced by product type, postal codes
    dropped. Each transaction row is one item.
    """
    import glob
    import numpy as np
    d = dcfg["compact_dir"]
    types = pd.read_csv(f"{d}/types.csv").set_index("type_id")["type"]
    t = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{d}/trans_tpart_*.csv.gz"))],
                  ignore_index=True)
    c = pd.read_csv(f"{d}/customers_compact.csv.gz", usecols=["cid", "age"]).dropna()
    t = t[t.cid.isin(c.cid)]
    base = pd.Timestamp(dcfg["day0"])
    first_end = (pd.Timestamp(dcfg["eligible_before"]) - base).days
    n = t[t.day <= first_end].groupby("cid").size()
    eligible = np.sort(n[n >= dcfg["min_purchases_sample"]].index.to_numpy())
    rng = np.random.default_rng(dcfg["sample_seed"])
    keep = rng.choice(eligible, size=min(dcfg["sample_size"], len(eligible)), replace=False)
    t = t[t.cid.isin(keep)]
    p = pd.DataFrame({"user_id": t.cid.to_numpy(),
                      "order_date": base + pd.to_timedelta(t.day.to_numpy(), unit="D"),
                      "unit_price": t.price.to_numpy() / 1e4,
                      "quantity": 1,
                      "category": types.loc[t.type_id.to_numpy()].to_numpy()})
    s = c[c.cid.isin(keep)].rename(columns={"cid": "user_id"})
    print(f"H&M: {len(eligible)} eligible customers, sampled {len(keep)}, {len(p)} rows", flush=True)
    return p, s
