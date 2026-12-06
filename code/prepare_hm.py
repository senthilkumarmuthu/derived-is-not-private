"""Make the compact H&M copy that configs/hm.json reads.

Usage: python prepare_hm.py <folder with articles.csv.zip, customers.csv.zip, transactions_train.csv.zip> data/hm_compact

Download the three files from the Kaggle competition "H&M Personalized Fashion
Recommendations" after accepting its rules. The output replaces customer and article
identifiers with row numbers, maps each article to its product type and drops postal
codes. Do not redistribute the output: the competition rules forbid it.
"""
import os, sys, zipfile
import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
art = pd.read_csv(zipfile.ZipFile(f"{src}/articles.csv.zip").open("articles.csv"),
                  usecols=["article_id", "product_type_name", "product_group_name"])
types = sorted(set(art.product_type_name))
t2i = {t: i for i, t in enumerate(types)}
a2i = {a: t2i[t] for a, t in zip(art.article_id, art.product_type_name)}
pd.Series(types).to_csv(f"{out}/types.csv", index_label="type_id", header=["type"])

cust = pd.read_csv(zipfile.ZipFile(f"{src}/customers.csv.zip").open("customers.csv"))
c2i = {c: i for i, c in enumerate(cust.customer_id)}
cust = cust.drop(columns=["customer_id", "postal_code"])
cust["cid"] = np.arange(len(cust))
cust.to_csv(f"{out}/customers_compact.csv.gz", index=False)

base = pd.Timestamp("2018-09-20")
reader = pd.read_csv(zipfile.ZipFile(f"{src}/transactions_train.csv.zip").open("transactions_train.csv"),
                     chunksize=4_000_000, dtype={"customer_id": str, "article_id": np.int64})
for i, ch in enumerate(reader):
    o = pd.DataFrame({"cid": ch.customer_id.map(c2i).astype(np.int32),
                      "day": (pd.to_datetime(ch.t_dat) - base).dt.days.astype(np.int16),
                      "type_id": ch.article_id.map(a2i).astype(np.int16),
                      "price": (ch.price * 1e4).round().astype(np.int32),
                      "channel": ch.sales_channel_id.astype(np.int8)})
    o.to_csv(f"{out}/trans_tpart_{i:02d}.csv.gz", index=False, compression="gzip")
    print("part", i, len(o), flush=True)
