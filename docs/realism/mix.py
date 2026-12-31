import sys; sys.path.insert(0,'../..'); import numpy as np, pandas as pd
from periomv.phantom import _grf
D=pd.read_csv('./own/v3_rerun/results/mt_s11/sites_scored.csv'); D=D[(D.ambiguous==0)&D.ref_rbl_p.notna()]; ids=np.sort(D.image_id.unique()); perm=np.random.default_rng(2026).permutation(ids); fit=set(perm[:100])
Af=D[D.image_id.isin(fit)].ref_rbl_p.values; Bh=D[~D.image_id.isin(fit)].ref_rbl_p.values
st=lambda x:[round(float(v),1) for v in (*np.percentile(x,[5,25,50,75,95]),100*(x<15).mean(),100*((x>=15)&(x<33.3)).mean(),100*(x>=33.3).mean())]
if __name__=='__main__':
    print('fit half',len(Af),st(Af)); print('real within/between image sd of log(1+x):',D.groupby('image_id').ref_rbl_p.std().median().round(1),D.groupby('image_id').ref_rbl_p.mean().std().round(1))
    def sim(med,sd,gsd,pd_,n=1500,seed=0):
        r=np.random.default_rng(seed); o=[]
        for _ in range(n):
            b=np.clip(med*np.exp(sd*r.standard_normal()),.05,9); sl=r.uniform(-.08,.08); amp=r.uniform(*gsd)
            for x in (-13,-5,-5,4,4,13): 
                pass
            xs=np.array([-13.,-5.8,-4.2,4.2,5.8,13.]); f=r.multivariate_normal(np.zeros(6),np.exp(-(xs[:,None]-xs)**2/(4*2.5**2))); H=np.clip(b+amp*f+sl*xs+.15,.1,9.5)
            for g in ((0,),(1,2),(3,4),(5,)):
                if r.random()<pd_:
                    k=g[r.integers(len(g))]; d=r.uniform(1.5,6.5); w=r.choice([.95,.5,.8,.9]); H[k]+=d*w*.6
                    if len(g)>1: H[g[0] if k==g[1] else g[1]]+=d*w*.1
            o+=list(100*H/np.repeat(r.uniform(11,14.5,3),2))
        return np.array(o)
    for a in [(1.15,.95,(.3,.8)),(.9,1.1,(.3,.8)),(.7,1.25,(.3,.8)),(.55,1.4,(.3,.9)),(.6,1.5,(.3,.9)),(.45,1.6,(.3,.9))]: print(a,st(sim(*a,.4)))
