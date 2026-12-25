"""Union Friendship Tower missing high-rise: OSM only mapped 3-level
podium. Government heritage record: 1985 first Shanghai building over
100m. Fit actual roof corner from segmented sky/roof silhouette in native
training crops; 278m and 294m reserved geometry checks."""
from pathlib import Path
import json,numpy as np,cv2
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
cv2.setNumThreads(1);d=Path('quality-pilot-387/south-context-tower-914');M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']}
guess={160:[450,150],180:[440,141],199:[430,130],220:[410,117],244:[385,100],260:[367,87],278:[346,71],294:[332,51]}
def project(k,X):
 q=M[k];v=(X-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;return v[:2]/v[2]*q['focalPx']+np.array(q['imageSize'])/2
def ray(k,u):
 q=M[k];v=np.array(q['rotationWorldToCamera']).T@np.r_[(u-np.array(q['imageSize'])/2)/q['focalPx'],1];return np.array(q['cameraWorldM']),v/np.linalg.norm(v)
corners={};evidence={}
for k,(x,y) in guess.items():
 im=np.asarray(Image.open(d/f'view-{k}.jpg').convert('RGB'));gray=im.mean(-1);pts=[]
 for u in range(x-45,x+46):
  sl=gray[max(0,y-38):min(gray.shape[0],y+60),u];idx=np.flatnonzero(sl<125)
  if len(idx)>0:pts.append((u,idx[0]+max(0,y-38)))
 P=np.array(pts)
 if len(P)<45:continue
 # Robust side lines with 8px center excluded. Highest point from actual
 # dark silhouette, not the guessed corner or reserved fit prediction.
 x0=float(P[np.argmin(P[:,1]),0]);left=P[P[:,0]<x0-7];right=P[P[:,0]>x0+7]
 if min(len(left),len(right))<12:continue
 def line(q):
  a=np.polyfit(q[:,0],q[:,1],1);z=least_squares(lambda x:np.polyval(x,q[:,0])-q[:,1],a,loss='soft_l1',f_scale=1).x;return z
 l,r=line(left),line(right)
 if l[0]>=-.08 or r[0]<=.08:continue
 u=float((r[1]-l[1])/(l[0]-r[0]));v=float(np.polyval(l,u));corners[k]=np.array([u,v]);evidence[k]={'peakPx':[u,v],'leftSlope':float(l[0]),'rightSlope':float(r[0]),'boundarySamples':len(P)};print(k,evidence[k])
train=[k for k in corners if k not in [278,294]];assert len(train)>=4
A=np.zeros((3,3));b=np.zeros(3)
for k in train:
 C,v=ray(k,corners[k]);Q=np.eye(3)-np.outer(v,v);A+=Q;b+=Q@C
X=np.linalg.lstsq(A,b,rcond=None)[0];X=least_squares(lambda X:np.concatenate([project(k,X)-corners[k] for k in train]),X,loss='soft_l1',f_scale=2).x
er={k:float(np.linalg.norm(project(k,X)-u)) for k,u in corners.items()}
rep={'worldRoofCornerM':X.tolist(),'trainingCameras':train,'trainingMedianPx':float(np.median([er[k] for k in train])),'reservePx':{str(k):er[k] for k in er if k not in train},'roofSilhouetteEvidence':evidence,'osmWay':446933506,'governmentHeritageSource':'https://english.shanghai.gov.cn/en-CultureHeritage/20240529/3f7be93757a54039a017ee4bd3114db6.html','reportedHeightM':107,'heightSource':'https://www.shobserver.cn/wx/detail.do?id=726728','limits':'Physical roof corner inferred from real silhouette, not entire tower geometry. OSM contains a three-level podium, not the tower. Whole-photo holdouts remain untouched.'}
(d/'union-roof-918-public.json').write_text(json.dumps(rep,indent=2));print(rep)
panel=Image.new('RGB',(1280,960),'#222222');g=ImageDraw.Draw(panel)
for i,k in enumerate(corners):
 im=Image.open(d/f'view-{k}.jpg');dr=ImageDraw.Draw(im);u=corners[k];v=project(k,X);dr.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white',width=2);dr.ellipse((v[0]-5,v[1]-5,v[0]+5,v[1]+5),outline='lime',width=2);dr.line((*u,*v),fill='white');im=im.crop((max(0,int(u[0]-100)),max(0,int(u[1]-35)),int(u[0]+100),int(u[1]+125))).resize((320,400));x=i%4*320;y=i//4*480;panel.paste(im,(x,y+25));g.text((x+6,y+5),f'{k}: {"reserved" if k not in train else "train"}, {er[k]:.2f}px',fill='white')
panel.save(d/'union-roof-918-proof-private.jpg',quality=94)
