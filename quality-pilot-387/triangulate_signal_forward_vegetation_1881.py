"""Training-only multi-view feature triangulation in photographed forward roadside vegetation.
Infer a source-supported canopy corridor; not a surveyed tree inventory. Reserve images are not read."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
from scipy.ndimage import binary_dilation
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-forward-vegetation-tracks-1881';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};train=[73,75,77,79,81,83,86,88]
mast=json.load(open(J/'signal-forward-roadside-fit-1878/forward-roadside-fit-public.json'))['pointsXYZ'];a=np.array(mast['M2Base'])[[0,2]];b=np.array(mast['M3Base'])[[0,2]];t=b-a;t/=np.linalg.norm(t);n=np.array([t[1],-t[0]]) # riverward
def frame(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q
def ray(i,xy):
 C,f,r,u,q=frame(i);d=f+(xy[0]-(q['W']-1)/2)*r/q['F']-(xy[1]-(q['H']-1)/2)*u/q['F'];return C,d/np.linalg.norm(d)
def proj(i,p):
 C,f,r,u,q=frame(i);v=p-C;z=v@f;return np.array([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z])
def solve(obs):
 T=[];u=[]
 for i,xy in obs:
  C,v=ray(i,xy);m=np.eye(3)-np.outer(v,v);T.append(m);u.append(m@C)
 return np.linalg.lstsq(sum(T),sum(u),rcond=None)[0]
def inCorr(p):
 along=(p[[0,2]]-a)@t;side=(p[[0,2]]-a)@n
 return -15<along<165 and -16<side<2.5 and -3<p[1]<22
def errors(obs,p):return np.array([np.linalg.norm(proj(i,p)-xy)for i,xy in obs])
def validDepth(obs,p):
 return all(3<np.linalg.norm(p-ray(i,xy)[0])<270 and ((p-ray(i,xy)[0])@ray(i,xy)[1])>0 for i,xy in obs)
sift=cv2.SIFT_create(nfeatures=8500,contrastThreshold=.005,edgeThreshold=13)
keys={};desc={};ims={};stats={}
for i in train:
 im=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'));ims[i]=im
 a0=im.astype(float)/255;R,G,B=a0.transpose(2,0,1);lum=a0.mean(2);green=(G>R*.85)&(G>B*1.08)&(lum<.62)&(lum>.025)&(G-B>.018)
 # Mask away ground, sky and river. Allow nearby trunk/branch features within 7px of foliage.
 mask=binary_dilation(green,iterations=5);mask[:110,:]=False;mask[575:,:]=False;mask[:,:465]=False
 gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8));gray=clahe.apply(gray)
 kk,dd=sift.detectAndCompute(gray,(mask*255).astype(np.uint8));keys[i]=np.array([x.pt for x in kk]);desc[i]=dd;stats[str(i)]={'features':len(kk),'greenMaskPx':int(mask.sum())}
 print(i,len(kk),flush=True)
bf=cv2.BFMatcher(cv2.NORM_L2);edges=[]
for ai,i in enumerate(train):
 for j in train[ai+1:ai+4]:
  if desc[i] is None or desc[j] is None:continue
  fw=bf.knnMatch(desc[i],desc[j],k=2);bw=bf.knnMatch(desc[j],desc[i],k=2)
  reverse={m.queryIdx:m.trainIdx for m,n in bw if m.distance<.78*n.distance}
  pairN=0
  for m,nn in fw:
   if m.distance>=.78*nn.distance or reverse.get(m.trainIdx)!=m.queryIdx:continue
   xi,xj=keys[i][m.queryIdx],keys[j][m.trainIdx];C1,d1=ray(i,xi);C2,d2=ray(j,xj);angle=np.degrees(np.arccos(np.clip(d1@d2,-1,1)))
   if angle<1.4:continue
   obs=[(i,xi),(j,xj)];p=solve(obs);e=errors(obs,p)
   if not inCorr(p) or not validDepth(obs,p) or e.max()>2.8:continue
   edges.append((float(e.mean()+.002*m.distance),(i,m.queryIdx),(j,m.trainIdx)));pairN+=1
  print(i,j,pairN,flush=True)
# Track union, merging only if there is no duplicate source row.
par={};members={}
def root(x):
 par.setdefault(x,x);members.setdefault(x,{x})
 if par[x]!=x:par[x]=root(par[x])
 return par[x]
for _,a0,b0 in sorted(edges):
 ra,rb=root(a0),root(b0)
 if ra==rb:continue
 ma,mb=members[ra],members[rb]
 if {i for i,_ in ma}&{i for i,_ in mb}:continue
 par[rb]=ra;members[ra]=ma|mb
P=[];E=[];N=[];C=[]
for r,ms in members.items():
 if root(r)!=r or len(ms)<3:continue
 obs=[(i,keys[i][j])for i,j in sorted(ms)];p=solve(obs);e=errors(obs,p)
 if not inCorr(p) or not validDepth(obs,p) or e.max()>4.0 or np.median(e)>2.1:continue
 C.append(np.median([ims[i][int(round(xy[1])),int(round(xy[0]))]for i,xy in obs],axis=0));P.append(p);E.append(e);N.append(len(obs))
P=np.asarray(P).reshape(-1,3);C=np.asarray(C).reshape(-1,3);N=np.asarray(N)
np.savez_compressed(O/'canopy-tracks-private.npz',xyz=P,rgb=C,sourceCount=N)
rep={'limits':'Forward foliage/trunk SIFT tracks using training-only masks and calibrated geometric filtering, no individual trees surveyed. Static assumption can fail in moving vegetation. ≥3 unique training cameras, max4px and median≤2.1px, source position uncertainty.','trainingRows':train,'featureStats':stats,'pairwiseConsistent':len(edges),'multiViewTrackCount':len(P),'medianReprojectionPx':float(np.median(np.concatenate(E)))if E else None,'boundsXYZ':[P.min(0).tolist(),P.max(0).tolist()]if len(P) else None,'mastOriginXZ':a.tolist(),'alongXZ':t.tolist(),'riverwardXZ':n.tolist()}
(O/'canopy-tracks-public.json').write_text(json.dumps(rep,indent=2));print(rep)
