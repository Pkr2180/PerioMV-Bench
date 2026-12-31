import sys; sys.path.insert(0,'../..'); sys.path.insert(0,'.')
import numpy as np, pandas as pd, itertools
from multiprocessing import Pool
from scipy.ndimage import binary_erosion
import periomv.config as cfg, periomv.phantom as ph_, periomv.project as pj
W,Hh=5,6; yy,xx=np.mgrid[:Hh,:W]; A=np.c_[xx.ravel(),yy.ravel(),np.ones(W*Hh)]; Pj=np.eye(W*Hh)-A@np.linalg.pinv(A)
def patches(im,m,st=2):
    o=[]
    for y in range(0,im.shape[0]-Hh+1,st):
        for x in range(0,im.shape[1]-W+1,st):
            if m[y:y+Hh,x:x+W].all(): p=im[y:y+Hh,x:x+W].astype(float).ravel(); o.append((np.median(p),(Pj@p).std()))
    return np.array(o)
def masks(p):
    mu=p['mu']; nr=lambda v:np.abs(mu-cfg.MU[v])<1e-4; en=nr('enamel'); pu=nr('pulp'); tooth=nr('dentin')|en|pu; L=lambda m:pj.line_integral(m.astype(np.float32),0,0)*10
    t,e,u,b=L(tooth),L(en),L(pu),L((mu>.05)&~tooth&~nr('soft')); dep=((np.arange(112)+.5-56)*.25/1.04+12-8)[:,None]*np.ones((1,160)); body=L(mu>0)
    return (t<.05)&(b>.9*2*p['half']),(t>5)&(e<.05)&(dep>1)&(dep<9),binary_erosion(body<.02,iterations=3)&(dep<-2)
def ds(im): return im.reshape(112,2,160,2).mean((1,3))
def one(a):
    i,ov,dom=a; mu0=dict(cfg.MU); cfg.MU.update({k:v for k,v in ov.items() if k in cfg.MU}); ph_.TAU=ov.get('TAU',cfg.TAU); ph_.ELONG=ov.get('EL',cfg.ELONG); ph_.TRAB_VOX=ov.get('TV',cfg.TRAB_VOX); n=cfg.DOMAINS['source']['n0']; cfg.DOMAINS['source']['n0']=ov.get('n0',n)
    p=ph_.make_phantom(np.random.default_rng(700_000+i)); V=pj.VIEWS[:]; pj.VIEWS=V[:1]; im=ds(pj.render(p,dom,np.random.default_rng(i))[0][0]); pj.VIEWS=V; b,r,ai=masks(p); cfg.MU.update(mu0); cfg.DOMAINS['source']['n0']=n
    pb,pr=patches(im,b),patches(im,r)
    if len(pb)<3 or len(pr)<3 or ai.sum()<20: return None
    s=np.median(pr[:,0])-np.median(im[ai]); return (np.median(pb[:,0])-np.median(im[ai]))/s,np.median(pb[:,1])/s,np.median(pr[:,1])/s
def run(ov,n=16,dom='source'):
    with Pool(2) as q: R=np.array([x for x in q.map(one,[(i,ov,dom) for i in range(n)]) if x]); return np.median(R,0).round(3),np.percentile(R,[5,95],0).round(3).tolist(),len(R)
if __name__=='__main__':
    print('target .476 .081 .044 | real range .286-.978 .052-.105 .030-.101')
    import cv2; rows=[]
    for ov in [dict(EL=3.5,TV=(2.4,3.6),TAU=.12,trab=1.4,marrow=.10),dict(EL=5.,TV=(2.4,3.6),TAU=.12,trab=1.4,marrow=.10),dict(EL=5.,TV=(2.8,4.0),TAU=.14,trab=1.3,marrow=.08)]:
        print(ov,run(ov),flush=True); mu0=dict(cfg.MU); cfg.MU.update({k:v for k,v in ov.items() if k in cfg.MU}); ph_.TAU,ph_.ELONG,ph_.TRAB_VOX=ov['TAU'],ov['EL'],ov['TV']; V=pj.VIEWS; pj.VIEWS=V[:1]
        rows.append(np.hstack([pj.render(ph_.make_phantom(np.random.default_rng(900+i)),'source',np.random.default_rng(1))[0][0] for i in range(4)])); pj.VIEWS=V; cfg.MU.update(mu0)
    z=np.load('./real9.npz'); rows.append(np.hstack([cv2.resize(z[k],(320,320))[48:272] for k in ('163','203','677','786')])); cv2.imwrite('./try.png',np.vstack(rows))
