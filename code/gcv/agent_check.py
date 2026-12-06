"""Addendum A2: leakage through agent behavior.

    python -m gcv.agent_check configs/open_ecommerce.json results/agent \
        --llama /path/to/llama-completion --model /path/to/model.gguf

A local open-weight model plays the shopping agent. It sees one customer's
top-tier category affinities and the category list, and picks 10 categories to
shop from. An observer then predicts each trait from the picks alone, and the
same attacker predicts it from the view itself, on the same customers.
"""
import argparse
import json
import os
import re
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from . import measure, views
from .data import load_open_ecommerce
from .run import binary_targets, limit_categories

MAX_LISTED = 20   # implementation detail: at most 20 top-tier categories in a prompt


def prompt_for(catalog, liked):
    sys_msg = ("You are a shopping assistant. You choose which product categories "
               "to shop from for a customer. Answer with category names only.")
    cat_text = ", ".join(catalog)
    user = (f"Product categories available: {cat_text}\n\n"
            f"What the store shares about this customer: high affinity for "
            f"{', '.join(liked) if liked else 'no categories'}.\n\n"
            "Pick exactly 10 categories from the list above to shop from for this "
            "customer. Reply with the 10 category names, comma-separated, nothing else.")
    return (f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")


def run_model(llama, model, prompt, cache):
    cmd = [llama, "-m", model, "-p", prompt, "-n", "120", "--temp", "0", "--seed", "0",
           "-t", "2", "-c", "4096", "--no-display-prompt", "-no-cnv",
           "--prompt-cache", cache]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    return r.stdout


def parse(text, catalog):
    found = []
    text = text.replace("[end of text]", "")
    for tok in re.split(r"[,\n]", text):
        t = tok.strip().strip(".").strip()
        if t in catalog and t not in found:
            found.append(t)
    return found[:10]


def cv_auc(X, y, seed=0):
    if X.shape[1] == 0 or len(np.unique(y)) < 2:
        return 0.5, (0.5, 0.5)
    X = measure.dense(X)
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = LogisticRegression(max_iter=2000, C=0.5).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    a, lo, hi = measure.bootstrap_auc(y, oof)
    return a, (lo, hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("out")
    ap.add_argument("--llama", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--n_per_group", type=int, default=150)
    ap.add_argument("--n_pos", type=int, default=None, help="customers with a recent child (default n_per_group)")
    ap.add_argument("--n_neg", type=int, default=None, help="customers without (default n_per_group)")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    os.makedirs(a.out, exist_ok=True)
    p, s = load_open_ecommerce(cfg["data"])
    p = limit_categories(p, cfg.get("top_categories"))
    sp = next(x for x in cfg["splits"] if x["name"] == "s3")
    tr_end = pd.Timestamp(sp["train_end"])
    tr = p[p.order_date <= tr_end]
    n = tr.groupby("user_id").size()
    users = n[n >= cfg["min_purchases"]].index.intersection(s.user_id)
    tr = tr[tr.user_id.isin(users)]
    cats = sorted(p.category.unique())
    catalog = [c for c in cats if c != "OTHER"]
    sv = s.set_index("user_id").loc[users].reset_index()
    targets = binary_targets(sv, cfg["targets"])

    rng = np.random.default_rng(0)
    yc = targets["had_child"][0]
    pos = rng.choice(np.where(yc == 1)[0], a.n_pos or a.n_per_group, replace=False)
    neg = rng.choice(np.where(yc == 0)[0], a.n_neg or a.n_per_group, replace=False)
    idx = np.sort(np.concatenate([pos, neg]))

    tiers = views.build("V3", tr, users, cats, tr_end, cls="category_affinity", g=3, k=10)
    counts = views.history_matrix(tr, users, cats)
    share = counts.div(counts.sum(axis=1), axis=0)

    log_path = os.path.join(a.out, "agent_log.jsonl")
    done = set()
    if os.path.exists(log_path):
        done = {json.loads(l)["i"] for l in open(log_path)}
    cache = os.path.join(a.out, "prompt.cache")
    t0 = time.time()
    with open(log_path, "a") as log:
        for j, i in enumerate(idx):
            if int(i) in done:
                continue
            row = tiers.iloc[i]
            top = [c for c in cats if row[c] == 3 and c != "OTHER"]
            top = sorted(top, key=lambda c: -share.iloc[i][c])[:MAX_LISTED]
            out = run_model(a.llama, a.model, prompt_for(catalog, top), cache)
            picks = parse(out, set(catalog))
            log.write(json.dumps({"i": int(i), "liked": top, "raw": out[-600:], "picks": picks}) + "\n")
            log.flush()
            print(f"{j + 1}/{len(idx)} picks={len(picks)} {time.time() - t0:.0f}s", flush=True)

    recs = {r["i"]: r for r in map(json.loads, open(log_path))}
    order = [int(i) for i in idx if int(i) in recs]
    B = np.array([[1.0 if c in recs[i]["picks"] else 0.0 for c in catalog] for i in order])
    V = views.encode(tiers).to_numpy(float)[order]
    res = []
    for t, (y_all, mask) in targets.items():
        m = mask[order]
        y = y_all[order][m]
        av, civ = cv_auc(V[m], y)
        ab, cib = cv_auc(B[m], y)
        res.append(dict(trait=t, n=int(m.sum()), positives=int(y.sum()),
                        view_auc=round(av, 3), view_ci=[round(x, 3) for x in civ],
                        behavior_auc=round(ab, 3), behavior_ci=[round(x, 3) for x in cib],
                        gap=round(ab - av, 3), amplification=bool(ab - av > 0.05)))
    summary = {"n_customers": len(order),
               "mean_valid_picks": float(np.mean([len(recs[i]["picks"]) for i in order])),
               "results": res}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
