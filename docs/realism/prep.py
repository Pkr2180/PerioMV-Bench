import numpy as np, cv2, glob, pandas as pd
R='own/v3_rerun/figures/'
def panels(f,col=None):
    im=cv2.imread(R+f); g=im.astype(int); H,W=g.shape[:2]
    return im
# panel boxes in original px, derived from displayed coordinates
s=2160/1945; A=cv2.imread(R+'fig3_cases.png'); P={}
for n,y in (('677',77),('786',685),('163',1293)): P[n]=A[int(y*s):int((y+531)*s),int(707*s):int((707+531)*s)]
s2=2160/1904; B=cv2.imread(R+'figs3_more_cases.png')
for n,x,y in (('946',266,76),('590',1089,76),('782',266,701),('545',1089,701),('890',266,1327),('203',1089,1327)): P[n]=B[int(y*s2):int((y+549)*s2),int(x*s2):int((x+549)*s2)]
S={}
for n,p in P.items():
    p=cv2.resize(p,(600,600),interpolation=cv2.INTER_AREA); c=p.max(2).astype(int)-p.min(2); m=cv2.dilate((c>25).astype(np.uint8),np.ones((5,5)))
    S[n]=(cv2.cvtColor(p,cv2.COLOR_BGR2GRAY),m)
np.savez('real9.npz',**{n:v[0] for n,v in S.items()},**{n+'_m':v[1] for n,v in S.items()})
T=np.zeros((3*620,3*620),np.uint8)
for i,(n,v) in enumerate(S.items()):
    q=v[0].copy()
    for k in range(0,600,100): q[k]=255; q[:,k]=255; cv2.putText(q,str(k),(k+2,12),0,.4,255,1); cv2.putText(q,str(k),(2,k+14),0,.4,255,1)
    cv2.putText(q,n,(500,590),0,.8,255,2); T[(i//3)*620:(i//3)*620+600,(i%3)*620:(i%3)*620+600]=q
cv2.imwrite('grid.png',T)
d=pd.read_csv('own/v3_rerun/results/mt_s11/sites_scored.csv'); print(d.axis_px.describe()); print(d[['ref_rbl','ref_rbl_p']].describe(percentiles=[.05,.25,.5,.75,.95]))
