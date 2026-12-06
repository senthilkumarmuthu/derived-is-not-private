"""Build the paper's tables from summary.csv and verdicts.csv.

    python -m gcv.tables results/main_open_ecommerce

Writes tables.md (for reading) and frontier.csv (one row per view setting:
utility ratio vs. worst-case attacker AUC across the five traits).
"""
import sys

import pandas as pd

TARGETS = ["age_45_plus", "income_75k_plus", "household_3_plus", "female", "had_child"]
LABEL = {"age_45_plus": "Age 45+", "income_75k_plus": "Income $75k+",
         "household_3_plus": "Household 3+", "female": "Female", "had_child": "Had a child"}


def fmt(m, lo, hi):
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def main(out):
    s = pd.read_csv(f"{out}/summary.csv", keep_default_na=False)
    for c in ("g", "k"):
        s[c] = s[c].astype(str).str.replace(r"\.0$", "", regex=True)
    s["key"] = s.apply(lambda r: r.view if r.view != "V3" else f"V3 {r.cls} g={r.g} k={r.k}", axis=1)
    get = lambda key, metric: s[(s.key == key) & (s.metric == metric)].iloc[0]

    keys = [k for k in s.key.unique() if k != "stored_index"]
    v1u = get("V1", "util_ndcg_best")["mean"]
    rows, frontier = [], []
    for k in keys:
        u = get(k, "util_ndcg_best")
        r = {"View": k, "NDCG@10": fmt(u["mean"], u["lo"], u["hi"]),
             "Utility vs V1": f"{u['mean'] / v1u:.3f}"}
        aucs = {}
        for t in TARGETS:
            a = get(k, f"auc_{t}")
            r[LABEL[t]] = fmt(a["mean"], a["lo"], a["hi"])
            aucs[t] = a["mean"]
        p, q = get(k, "recon_precision"), get(k, "recon_recall")
        r["Recon P/R"] = f"{p['mean']:.3f} / {q['mean']:.3f}"
        rows.append(r)
        frontier.append({"view": k, "util_ratio": u["mean"] / v1u,
                         "max_auc": max(aucs.values()), **aucs})
    t = pd.DataFrame(rows)
    v = pd.read_csv(f"{out}/verdicts.csv")
    with open(f"{out}/tables.md", "w") as f:
        f.write("## Utility and leakage by view (mean [95% CI] over runs)\n\n")
        f.write(t.to_markdown(index=False))
        f.write("\n\n## Verdicts on the locked thresholds\n\n")
        f.write(v.to_markdown(index=False))
    pd.DataFrame(frontier).to_csv(f"{out}/frontier.csv", index=False)
    print(open(f"{out}/tables.md").read())


if __name__ == "__main__":
    main(sys.argv[1])
