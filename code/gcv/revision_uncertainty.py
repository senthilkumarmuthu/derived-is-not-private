"""Paired bootstrap intervals for the gain kept and verdicts with uncertainty.
Uses bootstrap_replicates.npz written by revision_summary (same customer draws)."""
import os, sys, json
import numpy as np, pandas as pd

def main(out):
    cfg = json.load(open(os.path.join(out, "config.json")))
    th = cfg["revision"]["thresholds"]
    B = np.load(os.path.join(out, "bootstrap_replicates.npz"))
    get = lambda v, m: B[f"{v}|{m}"]
    views = sorted({k.split("|")[0] for k in B.files})
    traits = sorted({k.split("|")[1].split("__")[1] for k in B.files if k.split("|")[1].startswith("auc__")})
    pop, aff = get("V0_popularity", "ndcg_all"), get("AFF3_full_affinity", "ndcg_all")
    rows = []
    lab = lambda frac: "pass" if frac >= 0.975 else ("fail" if frac <= 0.025 else "indeterminate")
    for v in views:
        g = (get(v, "ndcg_all") - pop) / (aff - pop)
        d = dict(view=v, gain_lo=np.percentile(g, 2.5), gain_hi=np.percentile(g, 97.5),
                 T4=lab(np.mean(g >= th["T4_gain_kept"])))
        allp = g >= th["T4_gain_kept"]
        for t in traits:
            a, a1 = get(v, f"auc__{t}"), get("V1_raw_history", f"auc__{t}")
            ok2 = (a <= th["T2_auc_max"]) | ((a1 - a) / (a1 - 0.5) >= th["T2_removed_frac"])
            tp = get(v, f"tpr_at_1fpr__{t}")
            ok5 = tp <= th["T5_tpr_at_1fpr_max"]
            d[f"T2_{t}"], d[f"T5_{t}"] = lab(ok2.mean()), lab(ok5.mean())
            allp = allp & ok2 & ok5
        d["passes_all"] = lab(allp.mean())
        d["p_pass_all"] = float(allp.mean())
        rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "verdicts_uncertainty.csv"), index=False)
    return df

if __name__ == "__main__":
    df = main(sys.argv[1])
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))
