"""Can a simple computer test tell real from simulated? Leave-one-pair-out, texture and shape features, permutation p value."""
import numpy as np, json, base64, cv2, csv
from skimage.feature import local_binary_pattern, hog
from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.svm import LinearSVC
I=[cv2.imdecode(np.frombuffer(base64.b64decode(s.split(',')[1]),np.uint8),0) for s in json.load(open('images.json'))]; K=list(csv.DictReader(open('ANSWER_KEY_do_not_share.csv')))
y=np.array([k['truth']=='real' for k in K]).astype(int); q=lambda a:cv2.resize(a,(round(a.shape[1]*216/620),216),interpolation=cv2.INTER_AREA)
lbp=lambda a:np.concatenate([np.histogram(local_binary_pattern(q(a),8,r,'uniform'),bins=10,range=(0,10),density=True)[0] for r in(1,2,4)])
F={'texture':np.array([lbp(a) for a in I]),'brightness':np.array([np.histogram(a,bins=12,range=(0,256),density=True)[0] for a in I]),'shape':np.array([hog(cv2.resize(a,(64,128)),pixels_per_cell=(16,16),cells_per_block=(1,1)) for a in I])}
pr,ps=np.where(y==1)[0],np.where(y==0)[0]
def acc(X,y): 
    ok=[]
    for a,b in zip(pr,ps): te=[a,b]; tr=np.setdiff1d(np.arange(48),te); m=make_pipeline(StandardScaler(),LinearSVC(C=.01,max_iter=20000)).fit(X[tr],y[tr]); ok+=list(m.predict(X[te])==y[te])
    return np.mean(ok)
rng=np.random.default_rng(0)
for n,X in F.items():
    a=acc(X,y); null=[acc(X,rng.permutation(y)) for _ in range(100)]; print(n,'correct',round(100*a,1),'% ; shuffled labels mean',round(100*np.mean(null),1),'max',round(100*max(null),1))
