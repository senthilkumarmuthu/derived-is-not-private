import json, numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
from gcv.data import load_open_ecommerce
from gcv.run import limit_categories
from gcv import views
from gcv.revision import build_views, _ndcg_both, OTHER
from sklearn.model_selection import KFold
import os
OUT=sys.argv[1] if len(sys.argv)>1 else 'results/checks_dec'
os.makedirs(OUT,exist_ok=True)
cfg=json.load(open('configs/revision_open_ecommerce.json'))
cfg['departments']=json.load(open(cfg['departments_file']))
p,s=load_open_ecommerce(cfg['data']); p=limit_categories(p,cfg.get('top_categories'))
cats=sorted(p.category.unique()); named=[c for c in cats if c!=OTHER]
dmap=cfg['departments']
rows=[]
for sp in cfg['splits']:
    rng=np.random.default_rng(cfg['revision']['noise_seed']+int(sp['name'][1:]))
    te_=pd.Timestamp(sp['train_end']); tt=pd.Timestamp(sp['test_end'])
    tr=p[p.order_date<=te_]; te=p[(p.order_date>te_)&(p.order_date<=tt)]
    act=tr.groupby('user_id').size(); users=act[act>=cfg['min_purchases']].index.intersection(s.user_id)
    tr=tr[tr.user_id.isin(users)]
    Y=(views.history_matrix(te[te.user_id.isin(users)],users,cats)>0).astype(int).to_numpy()
    Hc=views.history_matrix(tr,users,cats).to_numpy(float); Hb=Hc>0; oc=cats.index(OTHER)
    c2=dict(cfg); c2['revision']=dict(cfg['revision'],grr_topdept_eps=[4,8])
    vs,_=build_views(tr,users,cats,te_,c2,rng)
    colidx={c:i for i,c in enumerate(cats)}
    def cat_scores(V):
        cols=list(V.columns); A=V.to_numpy(float)
        if set(cols)<=set(cats):
            out=np.zeros((len(users),len(cats)))
            for j,c in enumerate(cols): out[:,colidx[c]]=A[:,j]
            return out
        # department-level view -> spread to categories
        out=np.zeros((len(users),len(cats)))
        for c in named:
            d=dmap[c]
            if d in cols: out[:,colidx[c]]=A[:,cols.index(d)]
        return out
    direct={'own_top':Hc}
    for v in ['AFF3_full_affinity','TOP5_categories','TOP10_categories','TOP20_categories','DEPT3_department_affinity','DEPTTOP3_departments','DEPTTOP3_comboK10','DEPTTOP3_comboK50','RR_TOP10_eps4','GRR_TOPDEPT_eps4','GRR_TOPDEPT_eps8','PRICE3_price_tier']:
        if v in vs and v!='PRICE3_price_tier': direct[v]=cat_scores(vs[v])
    direct['V0_popularity']=np.zeros_like(Hc)
    res={k:[] for k in direct}; resn={k:[] for k in direct}; resx={k:[] for k in direct}
    for ftr,fte in KFold(5,shuffle=True,random_state=0).split(np.zeros(len(users))):
        pop=Y[ftr].mean(0)
        for k,S in direct.items():
            sc=S[fte]*10+pop  # view first, popularity breaks ties
            a,b=_ndcg_both(sc,Y[fte],Hb[fte],oc)
            sc2=sc.copy(); sc2[:,oc]=-np.inf; Y2=Y[fte].copy(); Y2[:,oc]=0
            from gcv.measure import _rank_metrics
            resx[k].append(_rank_metrics(sc2,Y2,10)['ndcg'])
            res[k].append(a); resn[k].append(b)
    for k in direct:
        rows.append(dict(split=sp['name'],view=k,ndcg_all=float(np.nanmean(np.concatenate(res[k]))),ndcg_new=float(np.nanmean(np.concatenate(resn[k]))),ndcg_named=float(np.nanmean(np.concatenate(resx[k])))))
    print(sp['name'],'done',flush=True)
d=pd.DataFrame(rows); d.to_csv(OUT+'/direct_use.csv',index=False)
print(d.groupby('view')[['ndcg_all','ndcg_named','ndcg_new']].mean().sort_values('ndcg_named',ascending=False).round(4))
