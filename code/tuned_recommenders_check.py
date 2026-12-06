# POST HOC: tuned recommenders on the named-category measure.
import json, numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
from gcv.data import load_open_ecommerce
from gcv.run import limit_categories
from gcv import views
from gcv.revision import build_views, OTHER, dense
from gcv.measure import _rank_metrics
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import os
OUT=sys.argv[1] if len(sys.argv)>1 else 'results/checks_dec'
os.makedirs(OUT,exist_ok=True)
cfg=json.load(open('configs/revision_open_ecommerce.json'))
cfg['departments']=json.load(open(cfg['departments_file']))
p,s=load_open_ecommerce(cfg['data']); p=limit_categories(p,cfg.get('top_categories'))
cats=sorted(p.category.unique()); oc=cats.index(OTHER); keep=[i for i in range(len(cats)) if i!=oc]
dmap=cfg['departments']; colidx={c:i for i,c in enumerate(cats)}
VIEWS=['V1_raw_history','AFF3_full_affinity','TOP5_categories','TOP10_categories','TOP20_categories','DEPT3_department_affinity','DEPTTOP3_departments','DEPTTOP3_comboK10','DEPTTOP3_comboK50','RR_TOP10_eps4','RR_AFF3_eps4','GRR_TOPDEPT_eps4','GRR_TOPDEPT_eps8','PRICE3_price_tier','V0_popularity']
def spread(V,users):
    cols=list(V.columns); A=V.to_numpy(float); out=np.zeros((len(users),len(cats)))
    if set(cols)<=set(cats):
        for j,c in enumerate(cols): out[:,colidx[c]]=A[:,j]
    elif all(c in set(dmap.values()) for c in cols):
        for c in cats:
            if c!=OTHER and dmap[c] in cols: out[:,colidx[c]]=A[:,cols.index(dmap[c])]
    else: return None
    return out
def cands(Xtr,Ytr,Xte,D_te,pop):
    out={'popularity':np.tile(pop,(len(Xte),1))}
    if D_te is not None: out['direct']=D_te*10+pop
    if Xtr.shape[1]>0 and Xtr.std(0).sum()>0:
        sc=StandardScaler().fit(Xtr); a,b=sc.transform(Xtr),sc.transform(Xte)
        for al in (1,10,100,1000): out[f'ridge{al}']=Ridge(alpha=al).fit(a,Ytr).predict(b)+1e-6*pop
        nn=NearestNeighbors(n_neighbors=200).fit(a); _,idx=nn.kneighbors(b)
        for k in (20,50,200): out[f'knn{k}']=Ytr[idx[:,:k]].mean(1)+1e-6*pop
    return out
def nd(S,Y): return _rank_metrics(S,Y,10)['ndcg']
rows=[]
for sp in cfg['splits']:
    rng=np.random.default_rng(cfg['revision']['noise_seed']+int(sp['name'][1:]))
    te_=pd.Timestamp(sp['train_end']); tt=pd.Timestamp(sp['test_end'])
    tr=p[p.order_date<=te_]; te=p[(p.order_date>te_)&(p.order_date<=tt)]
    act=tr.groupby('user_id').size(); users=act[act>=cfg['min_purchases']].index.intersection(s.user_id)
    tr=tr[tr.user_id.isin(users)]
    Y=(views.history_matrix(te[te.user_id.isin(users)],users,cats)>0).astype(int).to_numpy()[:,keep]
    Hc=views.history_matrix(tr,users,cats).to_numpy(float)
    c2=dict(cfg); c2['revision']=dict(cfg['revision'],grr_topdept_eps=[4,8])
    vs,_=build_views(tr,users,cats,te_,c2,rng)
    for v in VIEWS:
        X=np.nan_to_num(dense(vs[v].to_numpy(float))); D=spread(vs[v],users) if v not in ('V1_raw_history','V0_popularity','PRICE3_price_tier') else (Hc if v=='V1_raw_history' else None)
        D=None if D is None else D[:,keep]
        res=np.full(len(users),np.nan); chosen=[]
        for ftr,fte in KFold(5,shuffle=True,random_state=0).split(np.zeros(len(users))):
            pop=Y[ftr].mean(0)
            # inner selection on training customers only
            isc={}
            for itr,ite in KFold(3,shuffle=True,random_state=100).split(ftr):
                a,b=ftr[itr],ftr[ite]
                for m,S in cands(X[a],Y[a],X[b],None if D is None else D[b],Y[a].mean(0)).items():
                    isc.setdefault(m,[]).append(np.nanmean(nd(S,Y[b])))
            best=max(isc,key=lambda m:np.mean(isc[m])); chosen.append(best)
            res[fte]=nd(cands(X[ftr],Y[ftr],X[fte],None if D is None else D[fte],pop)[best],Y[fte])
        rows.append(dict(split=sp['name'],view=v,ndcg_named_tuned=float(np.nanmean(res)),chosen='|'.join(chosen)))
        np.save(OUT+f"/tuned_{sp['name']}_{v}.npy",res)
    np.save(OUT+f"/tuned_{sp['name']}_users.npy",np.asarray(users).astype(str))
    print(sp['name'],'done',flush=True)
d=pd.DataFrame(rows); d.to_csv(OUT+'/tuned_named.csv',index=False)
print(d.groupby('view').ndcg_named_tuned.mean().sort_values(ascending=False).round(4))
print(d[d.split=='s1'][['view','chosen']].to_string())
