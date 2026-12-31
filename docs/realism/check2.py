import sys; sys.path.insert(0,'.'); import json, heldout as h, numpy as np, pandas as pd, calib as K, mix
from multiprocessing import Pool
from scipy.stats import ks_2samp
from periomv.data import load; from periomv.phantom import make_phantom; from periomv.config import DOMAINS
D={d:load('../../data','test',d)['images'][:,0] for d in DOMAINS}
def one(i):
    b,r,a=K.masks(make_phantom(np.random.default_rng(23_000_000+i))); return [(i,d)+h.feat(D[d][i],b,r,a) for d in DOMAINS]
if __name__=='__main__':
    with Pool(2) as p: S=pd.DataFrame(sum(p.map(one,range(120)),[]),columns=['case','dom','bone','texture','root'])
    S.to_csv('./sim2_roi.csv',index=False); print(S.groupby('dom')[['bone','texture','root']].quantile([.05,.5,.95]).unstack().round(3).to_string())
    R=lambda s:(lambda d:pd.concat([100*d.loc[d.site.isin([m+'B',m+'L'])].groupby(['case','tooth']).true_loss_mm.mean()/d.groupby(['case','tooth']).root_mm.first() for m in 'MD']).values)(pd.read_csv(f'../../data/{s}_sites.csv'))
    out=dict(fit=mix.Af.tolist(),held=mix.Bh.tolist()); print('real fit ',len(mix.Af),mix.st(mix.Af)); print('real HELD',len(mix.Bh),mix.st(mix.Bh))
    for s in('train','test','test_severe'): x=R(s); out[s]=x.tolist(); print(s,len(x),mix.st(x),'KS vs held',round(ks_2samp(x,mix.Bh).statistic,2),'| fit vs held',round(ks_2samp(mix.Af,mix.Bh).statistic,2))
    json.dump(out,open('./rbl2.json','w'))
