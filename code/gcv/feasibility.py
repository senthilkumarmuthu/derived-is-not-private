"""Count users and positive labels per split. Reads no model outcomes.

    python -m gcv.feasibility configs/open_ecommerce.json
"""
import json
import sys

import pandas as pd

from .data import load_open_ecommerce
from .run import binary_targets, limit_categories


def main(path):
    cfg = json.load(open(path))
    p, s = load_open_ecommerce(cfg["data"])
    p = limit_categories(p, cfg.get("top_categories"))
    print(f"purchases={len(p):,} users={p.user_id.nunique():,} "
          f"categories_kept={p.category.nunique()} "
          f"share_in_OTHER={(p.category == 'OTHER').mean():.3f}")
    print(f"last order date: {p.order_date.max().date()}; "
          f"orders after 2022-12-31: {(p.order_date > '2022-12-31').sum():,}")
    rows = []
    for sp in cfg["splits"]:
        te_end, tr_end = pd.Timestamp(sp["test_end"]), pd.Timestamp(sp["train_end"])
        tr = p[p.order_date <= tr_end]
        te = p[(p.order_date > tr_end) & (p.order_date <= te_end)]
        n = tr.groupby("user_id").size()
        users = n[n >= cfg["min_purchases"]].index.intersection(s.user_id)
        te_u = te[te.user_id.isin(users)]
        test_cats = te_u.groupby("user_id").category.nunique().reindex(users, fill_value=0)
        sv = s.set_index("user_id").loc[users].reset_index()
        row = dict(split=sp["name"], users=len(users),
                   users_with_test_purchases=int((test_cats > 0).sum()),
                   median_test_categories=float(test_cats.median()))
        for t, (y, m) in binary_targets(sv, cfg["targets"]).items():
            row[f"{t}_pos/n"] = f"{int(y[m].sum())}/{int(m.sum())}"
        rows.append(row)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
