"""Actual native source radiance for two measured roof-front pavilions.
Fixed chamfered wall geometry and source-view angle selection; unobserved
back faces remain stone. Source material is dusk-only."""
from pathlib import Path
import numpy as np,cv2,json
from PIL import Image
p=Path('quality-pilot-387/customs-front-661');r=json.load(open(p/'roof-pavilions-683-private.json'))['pavilions'];m=json.load(open(p/'main-facade-663-report-private.json'));C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']};poly=np.array([[-1,-.7],[-.7,-1],[.7,-1],[1,-.7],[1,.7],[.7,1],[-.7,1],[-1,.7]])
def points(v,level,scale):
 e,n,re,rn,yt,yb=v;XZ=C+(e+poly[:,0]*re*scale)[:,None]*E+(n+poly[:,1]*rn*scale)[:,None]*N;return np.column_stack([XZ[:,0],np.full(8,level),XZ[:,1]])
def project(X,k):
 q=M[k];v=(X-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];return (v[...,:2]/v[...,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
reports={}
for kind,row in r.items():
 v=row['parameters'];top=v[4];base=v[5];center=C+E*v[0]+N*v[1];P=points(v,base+.22,.80);Q=points(v,top-.95,.80);rows=[]
 for i in range(8):
  j=(i+1)%8;W=H=192;u,y=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);X=(1-u[...,None])*((1-y[...,None])*Q[i]+y[...,None]*P[i])+u[...,None]*((1-y[...,None])*Q[j]+y[...,None]*P[j]);mid=X[H//2,W//2];n=mid[[0,2]]-center;n/=np.linalg.norm(n);cand=[]
  for ks,ob in row['observations'].items():
   k=int(ks);cam=np.array(M[k]['cameraWorldM']);d=cam[[0,2]]-mid[[0,2]];dist=np.linalg.norm(d);angle=(n@d)/dist
   if angle<.28:continue
   # measured cap silhouette offset, small bounded local correction.
   rim=project(points(v,top,1.),k);delta=np.array([(ob[0]+ob[1])*.5-rim[:,0].mean(),ob[2]-rim[:,1].min()]);delta=np.clip(delta,-5,5)
   uv=project(np.array([P[i],P[j],Q[j],Q[i]]),k);area=abs(cv2.contourArea(uv.astype('f4')));cand.append((angle**1.6*area,k,delta,angle,area))
  if not cand:continue
  score,k,delta,angle,area=max(cand,key=lambda x:x[0]);im=np.asarray(Image.open(p/f'view-{k}.jpg').convert('RGB'));uv=project(X,k)+delta;A=cv2.remap(im,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_CUBIC);alpha=np.clip(np.minimum.reduce([u,1-u,y,1-y])/.045,0,1)
  # Preserve true stone panel; conservative bright sky/golden background mask.
  RGB=A.astype('f4')/255;bad=((RGB[...,0]>.92)&(RGB[...,1]>.80)&(RGB[...,2]>.65))|((RGB[...,0]>.85)&(RGB[...,1]>.62)&(RGB[...,2]<.35));alpha*=~bad
  Image.fromarray(np.dstack([A,(alpha*255).astype('u1')]),'RGBA').save(p/f'{kind}-pavilion-face-{i}-686-rgba.png');rows.append({'face':i,'sourceCamera':k,'angleCos':float(angle),'nativeProjectedAreaPx':float(area),'sourceCorrectionPx':delta.tolist()})
 reports[kind]=rows
(p/'roof-pavilion-atlas-686-public.json').write_text(json.dumps({'rows':reports,'limits':'Actual training-source pavilion walls on fitted shape. Source views chosen by angle and projected area; unobserved sides remain inferred stone.'},indent=2));print(reports)
