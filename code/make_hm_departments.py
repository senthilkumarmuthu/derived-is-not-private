"""Rebuild configs/departments_hm.json from the H&M article table.

Each product type is mapped to the product group most of its articles belong to.
The map is not shipped because it is derived from H&M data, which may not be redistributed.

Usage: python make_hm_departments.py <folder with articles.csv.zip> configs/departments_hm.json
"""
import json
import sys
import zipfile

import pandas as pd

src, out = sys.argv[1], sys.argv[2]
art = pd.read_csv(zipfile.ZipFile(f"{src}/articles.csv.zip").open("articles.csv"),
                  usecols=["product_type_name", "product_group_name"])
counts = art.groupby(["product_type_name", "product_group_name"]).size().reset_index(name="n")
counts = counts.sort_values(["product_type_name", "n", "product_group_name"], ascending=[True, False, True])
mapping = counts.drop_duplicates("product_type_name").set_index("product_type_name")["product_group_name"]
with open(out, "w") as f:
    json.dump({k: mapping[k] for k in sorted(mapping.index)}, f, indent=1)
print(f"wrote {len(mapping)} product types to {out}")
