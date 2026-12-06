"""Print a compact table from summary.csv.

    python -m gcv.report results/synthetic_quick
"""
import sys

import pandas as pd

COLS = ["util_ndcg_best", "auc_age_45_plus", "auc_income_75k_plus",
        "auc_household_3_plus", "auc_female", "auc_had_child",
        "recon_precision", "recon_recall"]


def table(out_dir):
    s = pd.read_csv(f"{out_dir}/summary.csv", keep_default_na=False)
    s = s[s.metric.isin(COLS)]
    p = s.pivot_table(index=["view", "cls", "g", "k"], columns="metric",
                      values="mean", aggfunc="first")
    return p[[c for c in COLS if c in p.columns]].round(3)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(table(sys.argv[1]).to_string())
