"""Cross-station ground bridge attempt where SIFT failed due grazing
perspective. Direct fixed-plane photometric structure alignment uses
dark band and fine grout signals, bounded metric pose corrections,
spatial holdout cells reserved before optimization. No reserve photo.
Reject ambiguous stripe-only or incompatible high-frequency aligns."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import differential_evolution,minimize
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349');o=p/'ground-native-anchor-1361';o.mkdir(exist_ok=True);D=np.load(p/'expanded-ground-1356/coverage-1356-private.npz');M=D['masks'];C=D['colors'];names=list(D['names']);group=D['groups'];step=float(D['step']);H,W=M.shape[1:];cv2.setNumThreads(2);rng=np.random.default_rng(1360)
def normsmooth(a,m,s):
 return cv2.GaussianBlur(a*m,(0,0),s)/np.maximum(cv2.GaussianBlur(m.astype('f4'),(0,0),s),1e-4)
# The earlier native panorama ground atlas is independent 2026 TRAIN.
A=np.asarray(Image.open(Path('quality-pilot-387/public-day-ground-1146/native-anchor-1149/native-anchor-1149-private.png')).convert('RGBA'));Y,X=np.mgrid[:H,:W];u=((6.+(X+.5)*step-7.)/.035-.5).astype('f4');v=((90.+(Y+.5)*step-74.)/.035-.5).astype('f4');a=cv2.remap(A[...,:3],u,v,cv2.INTER_LINEAR);m=cv2.remap(A[...,3],u,v,cv2.INTER_NEAREST)>200;C=np.concatenate([C,a[None]]);M=np.concatenate([M,m[None]]);names.append('independent native 2026 dusk atlas');group=np.r_[group,2]
sig=[]
for a,m in zip(C,M):
 y=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('f4')/255.;g=normsmooth(y,m,1.1);med=normsmooth(y,m,10);big=normsmooth(y,m,40);# low/mid band pattern and small grout contrast
 lo=np.clip(med-big,-.2,.2).astype('f4');hi=np.clip(g-normsmooth(y,m,3.5),-.12,.12).astype('f4');safe=cv2.erode(m.astype('u1'),np.ones((9,9),'u1'))>0;sig.append((lo,hi,safe))
# Test strong cross-station bridge source and alternate same-station anchors.
j=len(names)-1;pairs=[(float((M[i]&M[j]).sum()*step**2),i,j) for i in [3,1,0,11,6,10]] # filtered by actual overlap

def corr(a,b):
 a=a-a.mean();b=b-b.mean();return float((a@b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-10))
def meanerr(a,b):return float(np.abs((a-a.mean())-(b-b.mean())).mean())
rows=[];proof=Image.new('RGB',(1000,310*len(pairs)),'#222');draw=ImageDraw.Draw(proof)
for row,(area,i,j) in enumerate(pairs):
 if area<5:continue
 L,Hh,m=sig[i];R,K,n=sig[j]
 # Fixed selection around nominal shared footprint; dilate only for
 # optimization search, final evidence exact eroded valid mask.
 dil=cv2.dilate(n.astype('u1'),np.ones((61,61),'u1'))>0;y,x=np.where(m&dil);P=np.stack([x,y],-1).astype('f4');A0=L[y,x];A1=Hh[y,x];cent=P.mean(0);select=(np.floor(x*step/1.2).astype(int)+2*np.floor(y*step/1.2).astype(int))%3!=1
 def sample(t,k,maxpoints=8000):
  ind=np.flatnonzero(k)
  if len(ind)>maxpoints:ind=ind[np.linspace(0,len(ind)-1,maxpoints).astype(int)]
  a,b,th,ls=t;cs,sn=np.cos(th),np.sin(th);mat=np.array([[cs,-sn],[sn,cs]],'f4')*np.exp(ls);v=(P[ind]-cent)@mat.T+cent+np.array([a,b],'f4')/step
  u,vv=v.T;u=u.astype('f4').reshape(1,-1);vv=vv.astype('f4').reshape(1,-1);valid=cv2.remap(n.astype('u1'),u,vv,cv2.INTER_NEAREST).ravel()>0
  if valid.sum()<200:return None
  q0=cv2.remap(R,u,vv,cv2.INTER_LINEAR).ravel()[valid];q1=cv2.remap(K,u,vv,cv2.INTER_LINEAR).ravel()[valid];z=ind[valid]
  return {'n':len(z),'fraction':len(z)/len(ind),'bandCorr':corr(A0[z],q0),'groutCorr':corr(A1[z],q1),'bandMAE':meanerr(A0[z],q0),'groutMAE':meanerr(A1[z],q1)}
 def objective(t):
  a=sample(t,select,4500)
  if a is None:return 10.
  # Both structural bands and grout, penalize reducing overlap unduly.
  return -(a['bandCorr']*.48+a['groutCorr']*.52)+.30*max(0.,.45-a['fraction'])+.004*np.linalg.norm(t[:2])**2
 b=[(-1.45,1.45),(-1.45,1.45),(-.085,.085),(-.10,.10)];base=sample(np.zeros(4),~select);baseT=sample(np.zeros(4),select);fit=differential_evolution(objective,b,popsize=5,maxiter=28,tol=.01,seed=1360+row,polish=False,workers=1);ref=minimize(objective,fit.x,method='Powell',bounds=b,options={'maxiter':12,'xtol':.005,'ftol':1e-4});t=ref.x if ref.fun<fit.fun else fit.x;test=sample(t,~select);tr=sample(t,select);qual=bool(base and test and tr and test['n']>=250 and test['bandCorr']>.45 and test['groutCorr']>.22 and (test['groutCorr']>base['groutCorr']+.07 or base['groutCorr']>.32) and (test['bandCorr']>base['bandCorr']+.06 or base['bandCorr']>.60) and test['fraction']>=base['fraction']*.7)
 a,b0,th,ls=t;cs,sn=np.cos(th),np.sin(th);mat=np.array([[cs,-sn],[sn,cs]])*np.exp(ls);trans=cent+np.array([a,b0])/step-mat@cent
 q={'sourceI':str(names[i]),'sourceJ':str(names[j]),'i':i,'j':j,'nominalOverlapM2':area,'trainBefore':baseT,'trainAfter':tr,'reservedBefore':base,'reservedAfter':test,'translationM':[float(a),float(b0)],'rotationDeg':float(np.degrees(th)),'scale':float(np.exp(ls)),'sourceIToJMatrix':np.c_[mat,trans].tolist(),'qualifiedBridge':qual};rows.append(q);print(q,flush=True)
 # Overlay transformed fine grout signals in red/teal to reveal double lines.
 warp=cv2.warpAffine(Hh,np.c_[mat,trans],(W,H),flags=cv2.INTER_LINEAR);wm=cv2.warpAffine(m.astype('u1'),np.c_[mat,trans],(W,H),flags=cv2.INTER_NEAREST)>0;both=wm&n;rgb=np.zeros((H,W,3),'u1');rgb[...,0]=np.uint8(np.clip((warp+.06)*2000,0,255));rgb[...,1]=np.uint8(np.clip((K+.06)*2000,0,255));rgb[...,2]=rgb[...,1];rgb[~both]=0;im=Image.fromarray(rgb);im.thumbnail((220,280));proof.paste(im,(5,row*310));draw.text((240,row*310+12),str(names[i])+' -> '+str(names[j]),fill='white');draw.text((240,row*310+32),f"reserve band {test['bandCorr']:.2f} grout {test['groutCorr']:.2f}, qualified {qual}" if test else 'no reserve overlap',fill='white')
proof.thumbnail((950,1700));proof.save(o/'anchor-1361-private.jpg',quality=91);rep={'rows':rows,'qualifiedBridges':sum(z['qualifiedBridge'] for z in rows),'limits':'Train-only 2025 day to independent 2026 dusk native metric anchor structure registration, spatial heldout grid cells, not independent photo. Must improve fine grout AND stripe correlation, not just repeated dark bands. Scene ground texture not selected by this test alone.'};(o/'anchor-1361-public.json').write_text(json.dumps(rep,indent=2));print('qualified bridges',rep['qualifiedBridges'],flush=True)
