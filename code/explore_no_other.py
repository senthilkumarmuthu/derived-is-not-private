# EXPLORATORY (not in the locked plan): utility with the OTHER bucket removed from ranking targets.
import os; os.environ["OMP_NUM_THREADS"]="1"
import json, numpy as np, pandas as pd
from gcv import views, measure
from gcv.data import load_open_ecommerce
from gcv.run import limit_categories
cfg = json.load(open('configs/open_ecommerce.json'))
p, s = load_open_ecommerce(cfg['data']); p = limit_categories(p, 200)
out = []
for sp in cfg['splits']:
    te_, tr_ = pd.Timestamp(sp['test_end']), pd.Timestamp(sp['train_end'])
    tr = p[p.order_date <= tr_]; te = p[(p.order_date > tr_) & (p.order_date <= te_)]
    n = tr.groupby('user_id').size(); users = n[n >= 20].index.intersection(s.user_id)
    cats = sorted(p.category.unique()); tr = tr[tr.user_id.isin(users)]
    keep = [i for i, c in enumerate(cats) if c != 'OTHER']
    Y = (views.history_matrix(te[te.user_id.isin(users)], users, cats) > 0).astype(int).to_numpy()[:, keep]
    for v, cls in [('V0', None), ('V1', None), ('V2', None), ('V3', 'category_affinity'), ('V3', 'price_tier'), ('V3', 'frequency_recency'), ('V3', 'life_stage')]:
        X = views.build(v, tr, users, cats, tr_, cls=cls, g=3, k=10, life_stage_categories=cfg['life_stage_categories'])
        if v == 'V3': X = views.encode(X)
        u = measure.utility(X.to_numpy(float), Y, 0)
        best = max(np.nanmean(u[m]['ndcg']) for m in u)
        out.append(dict(split=sp['name'], view=v + (f' {cls} g=3' if cls else ''), ndcg=best))
d = pd.DataFrame(out).groupby('view').ndcg.agg(['mean', 'std'])
d['vs_V1'] = d['mean'] / d.loc['V1', 'mean']
print(d.round(3).to_string())
d.to_csv('results/main_open_ecommerce/exploratory_no_other.csv')
