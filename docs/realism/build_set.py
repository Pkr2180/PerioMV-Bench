"""Reader-test image set: 24 real clinic films (CC BY 4.0, doi:10.17632/7pz9rrrr9n.1) and 24 simulated crops with matched frame. Fixed seed."""
import sys; sys.path.insert(0,'../..'); import numpy as np, cv2, csv, json, base64, os
from periomv.data import load
R={ # crop box as fractions (x0,y0,x1,y1) that leaves out film edges and cursors; CEJ-to-apex length as a fraction of full image height (sets the scale)
'n10':((.05,.03,.95,.95),.50),'n11':((.03,.04,.90,.97),.45),'n12':((.05,.05,.80,.95),.50),'n15':((.03,.08,.97,.97),.50),'n16':((.05,.04,.95,.95),.72),'n17':((.04,.04,.97,.93),.56),'n18':((.05,.03,.95,.92),.47),'n19':((.25,.04,.97,.93),.50),
'n20':((.15,.04,.95,.85),.50),'n22':((.04,.04,.96,.93),.52),'n23':((.04,.03,.92,.88),.55),'n24':((.04,.11,.95,.97),.55),'n25':((.04,.04,.96,.97),.60),'n26':((.04,.04,.94,.96),.55),'n9':((.04,.04,.88,.93),.50),'n7':((.14,.03,.97,.97),.40),
'p21':((.04,.04,.96,.88),.55),'p23':((.10,.03,.97,.88),.60),'pd3':((.14,.05,.97,.97),.47),'pd4':((.04,.04,.96,.97),.43),'pd5':((.12,.05,.97,.95),.60),'pd9':((.05,.05,.95,.96),.62),'pd10':((.03,.10,.93,.80),.50),'pd20':((.08,.05,.97,.97),.68)}
rng=np.random.default_rng(20261228); PX=8.32; fold=lambda n:{'n':'Normal Teeth','p':'Periapical Diseases','pd':'Periodontitis'}[n.rstrip('0123456789')]
def finish(a):
    a=a.astype(np.float32); lo,hi=np.percentile(a,[1,99]); a=(np.clip((a-lo)/(hi-lo),0,1)*255).astype(np.uint8)
    if rng.random()<.5: a=a[:,::-1]
    s=620/a.shape[0]; return cv2.resize(a,(round(a.shape[1]*s),620),interpolation=cv2.INTER_CUBIC)
I=load('../../data','test','source',native=True)['images']; S=[r for r in csv.DictReader(open('../../data/test_sites.csv'))]
shown={0,1,2,3}|{int(json.load(open('fig_case.json')))} if os.path.exists('fig_case.json') else {0,1,2,3}
cases=rng.permutation([c for c in range(120) if c not in shown])[:24]; out=[]
for k,(n,(b,L)) in enumerate(R.items()):
    im=cv2.imread(f'./ext_Dental-RVG-a/{fold(n)}/{n}.png',0); assert im is not None,n; H,W=im.shape; f=PX*12.75/(L*H); q=im[int(b[1]*H):int(b[3]*H),int(b[0]*W):int(b[2]*W)]; q=cv2.resize(q,None,fx=f,fy=f,interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_CUBIC)
    if q.shape[0]>216: d=q.shape[0]-216; q=q[d//2:d//2+216]
    h,w=q.shape; out.append(('real',n,finish(q)))
    c=int(cases[k]); t=int(rng.integers(3)); v=int(rng.integers(5)); x=np.mean([float(r['x_mm']) for r in S if int(r['case'])==c and int(r['tooth'])==t]); cx=160+(x-18)*PX+rng.uniform(-.15,.15)*w; top=int(np.clip(79-rng.uniform(.2,.36)*h,0,224-h)); l=int(np.clip(cx-w/2,0,320-w))
    out.append(('simulated',f'test {c} view {v+1}',finish(I[c,v][top:top+h,l:l+w])))
o=rng.permutation(len(out)); J=[]; K=[]
for j,i in enumerate(o):
    s,src,a=out[i]; ok,buf=cv2.imencode('.jpg',a,[cv2.IMWRITE_JPEG_QUALITY,88]); J.append('data:image/jpeg;base64,'+base64.b64encode(buf).decode()); K.append((f'{j+1:02d}',s,src))
json.dump(J,open('images.json','w')); w=csv.writer(open('ANSWER_KEY_do_not_share.csv','w')); w.writerow(['image','truth','source']); w.writerows(K)
T=np.full((6*330,8*230),40,np.uint8)
for j,i in enumerate(o):
    a=cv2.resize(out[i][2],None,fx=.5,fy=.5); a=a[:, :226]; y,x=(j//8)*330+16,(j%8)*230; T[y:y+310,x:x+a.shape[1]]=a; cv2.putText(T,f"{j+1} {out[i][0][0]}",(x,y-3),0,.45,255,1)
cv2.imwrite('check.png',T); print(len(J),sum(map(len,J))//1024,'KB')
