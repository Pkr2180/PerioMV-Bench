import sys; sys.path.insert(0,'../..')
import numpy as np, pandas as pd, cv2, json
from multiprocessing import Pool
from scipy.stats import ks_2samp
from scipy.ndimage import binary_erosion, uniform_filter
from periomv.config import *; from periomv.phantom import make_phantom; from periomv.project import line_integral
PXMM=600/512*223.5/12.75; F=1/(PXMM*PIX)          # real scale: median CEJ-apex length set equal to the simulator's mean root length
ROI={'677':[(495,190,525,270),(430,180,470,260),(120,510,180,535)],'786':[(225,330,262,400),(175,290,210,340),(180,15,260,45)],'163':[(405,250,430,330),(290,250,320,340),(110,80,220,140)],
'946':[(345,340,375,420),(400,330,440,380),(80,70,170,130)],'590':[(110,50,190,130),(320,260,360,330),(250,440,285,500)],'782':[(130,30,200,65),(180,130,230,220),(20,440,120,500)],
'545':[(360,230,385,320),(270,250,325,330),(205,470,222,550)],'890':[(60,220,130,320),(395,180,430,250),(302,150,314,200)],'203':[(165,370,190,460),(260,370,310,470),(150,30,400,90)]}
def sd_local(im,mask):                                 # texture: SD after removing a 2.25 mm moving average
    im=im.astype(float); w=uniform_filter(mask.astype(float),9); m=uniform_filter(im*mask,9)/np.maximum(w,1e-6); return float((im-m)[mask].std())
def feats(im,b,r,a):
    A,R,B=np.median(im[a]),np.median(im[r]),np.median(im[b]); s=R-A
    return (B-A)/s, sd_local(im,b)/s, sd_local(im,r)/s
def real():
    z=np.load('real9.npz'); out=[]; vis=[]
    for n,rs in ROI.items():
        im,ov=z[n],z[n+'_m'].astype(bool); q=cv2.resize(im,None,fx=F,fy=F,interpolation=cv2.INTER_AREA); M=[]
        for x0,y0,x1,y1 in rs:
            m=np.zeros(im.shape,np.uint8); m[y0:y1,x0:x1]=1; m[ov]=0; M.append(cv2.resize(m.astype(np.float32),q.shape[::-1],interpolation=cv2.INTER_AREA)>.99)
        out.append((n,)+feats(q,*M)); v=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
        for (x0,y0,x1,y1),c in zip(rs,((0,200,255),(255,120,0),(0,220,0))): cv2.rectangle(v,(x0,y0),(x1,y1),c,2)
        vis.append(v)
    cv2.imwrite('roi_real.png',np.vstack([np.hstack(vis[i:i+3]) for i in (0,3,6)])); return pd.DataFrame(out,columns=['id','bone_ratio','bone_texture','root_texture'])
ims={d:np.load(f'../../data/test__{d}_images.npz')['images'] for d in DOMAINS}
def sim(i):
    ph=make_phantom(np.random.default_rng(13_000_000+i)); mu=ph['mu']; near=lambda v:np.abs(mu-v)<1e-4
    tooth=near(MU['dentin'])|near(MU['enamel']); pul=near(MU['pulp']); tooth|=pul
    P=lambda m:line_integral(m.astype(np.float32),0,0)*10
    t=P(tooth); body=P(mu>0); en=P(near(MU['enamel'])); bone=P((mu>.05)&~tooth&~near(MU['soft']))
    row=(np.arange(DET_H)+.5-DET_H/2)*PIX+NZ*VOX/2-Z_CEJ; dep=np.broadcast_to(row[:,None],t.shape)      # approx mm below CEJ
    b=binary_erosion((t<.05)&(bone>.93*2*ph['half']),iterations=1); r=binary_erosion((t>5.5)&(en<.05)&(dep>1)&(dep<8)&(P(pul)<.3),iterations=1); a=binary_erosion(body<.02,iterations=3)&(dep<-2)
    if min(b.sum(),r.sum(),a.sum())<60: return []
    return [(i,d)+feats(ims[d][i,0],b,r,a) for d in DOMAINS]
def roots(rng,sev=False):
    w=rng.uniform(7.5,11,3) if not sev else rng.uniform(6.5,9,3); rng.uniform(-1,1); o=[]
    for _ in w: rng.uniform(-.5,.5); rng.uniform(7.5,9.5); o.append(rng.uniform(11,14.5)); rng.uniform(3,4.5); rng.normal(0,5); rng.normal(0,5)
    return o
def rbl(split,s0,sev=False):
    d=pd.read_csv(f'../../data/{split}_sites.csv'); o=[]
    for c,g in d.groupby('case'):
        R=roots(np.random.default_rng(s0+c),sev)
        for t,h in g.groupby('tooth'):
            v=h.set_index('site').true_loss_mm
            for p in 'MD': o.append((c,100*(v[p+'B']+v[p+'L'])/2/R[t],100*min(v[p+'B'],v[p+'L'])/R[t]))
    return pd.DataFrame(o,columns=['case','mean','min'])
if __name__=='__main__':
    Rl=real(); 
    with Pool(2) as p: S=pd.DataFrame(sum(p.map(sim,range(120)),[]),columns=['case','dom','bone_ratio','bone_texture','root_texture'])
    Rl.to_csv('real_roi.csv',index=False); S.to_csv('sim_roi.csv',index=False)
    print(Rl.round(3)); k=['bone_ratio','bone_texture','root_texture']; print('real median',Rl[k].median().round(3).to_dict(),'range',Rl[k].min().round(3).to_dict(),Rl[k].max().round(3).to_dict())
    print(S.groupby('dom')[k].median().round(3),S.case.nunique()); print(S.groupby('dom')[k].quantile([.05,.95]).round(3))
    d=pd.read_csv('own/v3_rerun/results/mt_s11/sites_scored.csv'); d=d[d.ambiguous==0]; r=d.ref_rbl_p.dropna(); q=[5,25,50,75,95]; band=lambda x:[round(100*float(((x>=a)&(x<b)).mean()),1) for a,b in((0,15),(15,33.3),(33.3,101))]
    print('real strict n',d.ref_rbl.notna().sum(),np.percentile(d.ref_rbl.dropna(),q).round(1),band(d.ref_rbl.dropna())); print('real proj n',len(r),d[d.ref_rbl_p.notna()].image_id.nunique(),np.percentile(r,q).round(1),band(r))
    out={'real':r.tolist()}
    for sp,s0,v in(('train',11_000_000,False),('test',13_000_000,False),('test_severe',14_000_000,True)):
        x=rbl(sp,s0,v); out[sp]=x['mean'].tolist()
        for m in('mean','min'): print(sp,m,len(x),np.percentile(x[m],q).round(1),band(x[m]),'KS',round(ks_2samp(x[m],r).statistic,2))
    json.dump(out,open('rbl.json','w'))

