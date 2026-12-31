"""Held-out realism check. Real: clinic RVG set (CC BY 4.0, doi:10.17632/7pz9rrrr9n.1), never used for tuning. Regions fixed before any score was computed. Fractions of image width/height; L = CEJ-to-apex length as a fraction of image height."""
import sys; sys.path.insert(0,'../..'); sys.path.insert(0,'.')
import numpy as np, pandas as pd, cv2, calib as K
from compare import ROI as DROI, F as DF
K.W,K.Hh=3,6; yy,xx=np.mgrid[:6,:3]; A=np.c_[xx.ravel(),yy.ravel(),np.ones(18)]; K.Pj=np.eye(18)-A@np.linalg.pinv(A)
R={'pd12':((.53,.63,.52,.70),(.70,.80,.48,.70),(.57,.63,.37,.43),.65),'pd16':((.45,.57,.65,.87),(.32,.42,.55,.72),(.55,.95,.03,.2),.62),'pd17':((.42,.57,.5,.65),(.67,.79,.33,.55),(.45,.55,.29,.43),.72),
'pd19':((.40,.49,.5,.66),(.10,.24,.35,.60),(.42,.5,.2,.33),.70),'pd21':((.44,.55,.64,.74),(.64,.77,.38,.62),(.43,.54,.5,.6),.75),'pd3':((.26,.39,.48,.63),(.66,.8,.28,.5),(.29,.38,.31,.41),.47),
'pd4':((.57,.71,.52,.65),(.3,.46,.29,.53),(.59,.68,.36,.45),.43),'pd10':((.18,.32,.52,.62),(.39,.5,.36,.6),(.05,.4,.02,.12),.5),'pd13':((.25,.42,.6,.8),(.53,.6,.3,.48),(.35,.43,.44,.49),.63),
'n11':((.45,.64,.52,.7),(.26,.4,.42,.6),(.01,.1,.28,.38),.45),'n17':((.84,.98,.55,.8),(.16,.32,.53,.67),(.86,.97,.36,.43),.56),'n18':((.86,.97,.62,.87),(.22,.38,.48,.67),(.93,.99,.41,.47),.47),
'n19':((.30,.41,.67,.82),(.7,.82,.48,.67),(.2,.8,.02,.12),.5),'n23':((.51,.61,.63,.77),(.25,.42,.46,.65),(.05,.25,.02,.08),.55),'n24':((.45,.6,.58,.77),(.19,.33,.46,.67),(.95,.99,.3,.45),.55),'n7':((.02,.14,.43,.63),(.35,.5,.5,.65),(.9,.98,.3,.42),.40)}
def feat(q,b,r,a):
    pb,pr=K.patches(q,b,1),K.patches(q,r,1)
    if len(pb)<1 or len(pr)<1 or a.sum()<2: return (np.nan,)*3
    s=np.median(pr[:,0])-np.median(q[a]); return (np.median(pb[:,0])-np.median(q[a]))/s,np.median(pb[:,1])/s,np.median(pr[:,1])/s
def real():
    o=[]; T=[]
    for n,(b,r,a,L) in R.items():
        im=cv2.imread(f"./ext_Dental-RVG-a/{'Periodontitis' if n[0]=='p' else 'Normal Teeth'}/{n}.png",0); h,w=im.shape; f=12.75/(L*h)/.25; q=cv2.resize(im,None,fx=f,fy=f,interpolation=cv2.INTER_AREA); H,W=q.shape
        def m(z,g): k=np.zeros(im.shape,np.float32); k[int(z[2]*h):int(z[3]*h),int(z[0]*w):int(z[1]*w)]=1; return cv2.resize(k,(W,H),interpolation=cv2.INTER_AREA)>.5
        o.append((n,)+feat(q,m(b,0),m(r,0),m(a,0))); v=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
        for z,c in zip((b,r,a),((0,200,255),(255,120,0),(0,220,0))): cv2.rectangle(v,(int(z[0]*w),int(z[2]*h)),(int(z[1]*w),int(z[3]*h)),c,2)
        v=cv2.resize(v,(int(w*400/h),400)); v=v[:,:300]; T.append(np.hstack([v,np.zeros((400,300-v.shape[1],3),np.uint8)]))
    cv2.imwrite('./rvg_roi.png',np.vstack([np.hstack(T[i:i+8]) for i in (0,8)])); return pd.DataFrame(o,columns=['id','bone','texture','root'])
def denpar():
    z=np.load('./real9.npz'); o=[]
    for n,rs in DROI.items():
        im,ov=z[n],z[n+'_m'].astype(bool); q=cv2.resize(im,None,fx=DF,fy=DF,interpolation=cv2.INTER_AREA); M=[]
        for x0,y0,x1,y1 in rs: m=np.zeros(im.shape,np.uint8); m[y0:y1,x0:x1]=1; m[ov]=0; M.append(cv2.resize(m.astype(np.float32),q.shape[::-1],interpolation=cv2.INTER_AREA)>.5)
        o.append((n,)+feat(q,*M))
    return pd.DataFrame(o,columns=['id','bone','texture','root'])
if __name__=='__main__':
    r=real(); print(r.round(3).to_string()); r.to_csv('rvg_roi.csv',index=False)
