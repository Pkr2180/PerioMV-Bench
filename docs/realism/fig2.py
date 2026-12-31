import numpy as np, pandas as pd, json, cv2, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","Times New Roman"],"font.size":12,"axes.spines.top":False,"axes.spines.right":False})
r='./'; D='../../data/'; z=np.load(r+'real9.npz'); s=np.load(D+'test__source_images.npz')['images']; J=json.load(open(r+'rbl2.json')); S=pd.read_csv(r+'sim2_roi.csv'); S=S[S.dom=='source']; V=pd.read_csv(r+'rvg_roi.csv').dropna(); P=pd.read_csv(r+'denpar_roi3.csv').dropna()
O=np.load('../../data/test__source_images.npz')['images']; print(len(V),len(P))
RE,SI="#222222","#eb6834"; f=plt.figure(figsize=(12,9.8)); G=f.add_gridspec(3,12,height_ratios=[1,.8,1.2],hspace=.33,wspace=1.2); rv=lambda n,b:cv2.imread(r+f"ext_Dental-RVG-a/{'Periodontitis' if n[0]=='p' else 'Normal Teeth'}/{n}.png",0)[b]
for k,(i,t) in enumerate([(z['163'],'Real, DenPAR'),(z['677'],'Real, DenPAR'),(rv('n6',np.s_[:,:]),'Real, clinic set'),(rv('pd13',np.s_[:,:]),'Real, clinic set')]): a=f.add_subplot(G[0,3*k:3*k+3]); a.imshow(i,cmap='gray'); a.axis('off'); a.set_title(t,fontsize=12)
for k in range(4): a=f.add_subplot(G[1,3*k:3*k+3]); a.imshow(s[k,0],cmap='gray'); a.axis('off'); a.set_title(f'Simulated, test case {k+1}',fontsize=12)
a=f.add_subplot(G[2,:5]); g=np.linspace(0,100,401)
for k,n,c,l in (('held','Real, 100 images not used for tuning',RE,'-'),('test','Simulated, standard test',SI,'--')): v=np.sort(J[k]); a.plot(g,100*np.searchsorted(v,g,'right')/len(v),color=c,ls=l,lw=2.2,label=n)
a.set_xlabel('Bone loss (% of root length)'); a.set_ylabel('Sites at or below this value (%)'); a.legend(loc='lower right',fontsize=11,framealpha=1,edgecolor='white'); a.grid(alpha=.25); a.set_xlim(0,100); a.set_ylim(0,101)
for j,(k,t) in enumerate((('bone','Bone brightness\nrelative to root'),('texture','Bone texture\n(relative SD)'))):
    a=f.add_subplot(G[2,(6 if j==0 else 9):(9 if j==0 else 12)]); q=np.random.default_rng(0)
    for x,d in ((0,V),(1,P)): a.plot(x+q.uniform(-.13,.13,len(d)),d[k],'o',color=RE,ms=5.5)
    m=np.percentile(S[k],[5,50,95]); a.errorbar(2,m[1],yerr=[[m[1]-m[0]],[m[2]-m[1]]],fmt='D',color=SI,ms=7,lw=1.8); a.set_xticks(range(3),['Clinic','DenPAR','Simul.'],fontsize=11); a.set_title(t,fontsize=12); a.set_ylim(0); a.set_xlim(-.5,2.5); a.grid(axis='y',alpha=.25)
f.savefig(r+'fig9_v2.png',dpi=220,bbox_inches='tight',facecolor='white')
