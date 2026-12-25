"""Native nearly frontal training radiance on the measured Art Deco plate.
Explicit source silhouette excludes adjacent sky/side-wall pixels. Never
include held-out panorama colors. Lower tree/lamp occlusions remain absent."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/trade-union-front-689')
r=json.load(open(p/'window-axes-690-private.json')); old=json.load(open(p/'front-native-692-report-private.json'))
C=np.array(old['centerXZ']);a=np.deg2rad(old['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)])
M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']};obs={int(k):v for k,v in r['observations'].items()}
# The only top-crown source is near-normal view 60, whose visual outline
# avoids the neighboring building and the oblique side seen from view40.
# Native source 60 coordinates normalized to a 1000px display.
outline=np.array([(440,448),(469,448),(469,468),(511,468),(515,417),(527,417),(530,404),(540,404),(542,385),(546,397),(549,404),(559,404),(561,417),(571,417),(574,468),(617,468),(618,448),(648,448),(655,608),(652,669),(616,669),(606,647),(592,642),(578,626),(559,620),(546,602),(528,591),(518,589),(503,575),(494,569),(486,557),(472,558),(468,588),(460,582),(457,557),(447,545),(440,507)],dtype='f4')*1.44
# Keep additional secondary view evidence only on clear central body.
polys={60:outline.astype('i4'),40:np.array([(645,677),(731,677),(735,651),(826,651),(831,676),(925,677),(925,825),(855,825),(835,795),(818,805),(800,819),(753,817),(724,810),(710,798),(680,808),(647,818)],'i4'),15:np.array([(665,685),(899,678),(899,803),(865,807),(830,820),(802,802),(758,791),(723,805),(688,793),(665,805)],'i4'),-10:np.array([(691,692),(857,683),(857,782),(819,776),(789,800),(748,785),(709,792),(691,779)],'i4')}
n0,n1=-6.8,17.1;y0,y1=1.0,30.0;W,H=800,960
xx,yy=np.meshgrid(np.linspace(n0,n1,W,endpoint=False)+(n1-n0)/W*.5,np.linspace(y1,y0,H,endpoint=False)-(y1-y0)/H*.5)
XZ=C+N*xx[...,None];P=np.stack([XZ[...,0],yy,XZ[...,1]],-1)
axes=np.array(r['windowAxesAlongM']);P0=np.array(r['worldM'])
def project(P,k):
 q=M[k];v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];return (v[...,:2]/v[...,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
A=[];V=[]
for k,p0 in polys.items():
 im=np.asarray(Image.open(p/f'view-{k}.jpg').convert('RGB'),dtype='f4')/255;mask=np.zeros(im.shape[:2],'u1');cv2.fillPoly(mask,[p0],255)
 uv=project(P,k);res=np.array(obs[k])-project(P0,k);du=np.stack([np.interp(xx,axes,res[:,0,j]) for j in (0,1)],-1);dl=np.stack([np.interp(xx,axes,res[:,1,j]) for j in (0,1)],-1);t=np.clip((yy-r['lowerWindowCenterY'])/r['levelSpacingM'],0,1)[...,None];uv+=np.clip(du*t+dl*(1-t),-7,7)
 z=cv2.remap(im,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_CUBIC)
 ok=cv2.remap(mask,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_NEAREST)>0
 if k!=60:ok&=yy<19.5
 # Reject residual sky/hot lamp pixels outside a plausible masonry range.
 ok&=~((z[...,0]>.86)&(z[...,1]>.70)&(z[...,2]>.60)&(yy>17))
 # Golden lamp glare, branches, foreground excluded in masks. Conservative
 # lower orange cast rejection, but keep actual lighted windows.
 ok&=~((yy<10)&(z[...,0]>.80)&(z[...,1]<.72)&(z[...,2]<.27))
 A.append(z);V.append(ok)
A=np.stack(A);V=np.stack(V);blur=np.stack([cv2.GaussianBlur(z,(0,0),2) for z in A]);confirm=V[0]&(((abs(blur-blur[0:1]).mean(-1)<.16)&V).sum(0)>=2)
rgb=A[0].copy();valid=V[0].copy()
for i in range(1,len(A)):
 # Fill only when two other observations agree, never a second side view.
 agree=((abs(blur-blur[i:i+1]).mean(-1)<.14)&V).sum(0)>=2
 add=(~valid)&V[i]&agree;rgb=np.where(add[...,None],A[i],rgb);valid|=add
alpha=np.clip(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/4,0,1)
Image.fromarray((np.clip(np.concatenate([rgb,alpha[...,None]],-1),0,1)*255).astype('u1'),'RGBA').save(p/'front-clean-696-rgba.png')
report={'centerXZ':C.tolist(),'eastNormalAngleDeg':old['eastNormalAngleDeg'],'alongRangeM':[n0,n1],'heightRangeM':[y0,y1],'actualSourceTexels':int(valid.sum()),'corroboratedTexels':int(confirm.sum()),'corroboratedAreaM2':float(confirm.mean()*(n1-n0)*(y1-y0)),'primaryCamera':60,'limits':'Actual nearly-normal facade source, upper crown direct single observation, secondary lower fills only when two source colors agree. Excluded foliage/glare, unseen lower surfaces remain inferred.'}
(p/'front-clean-696-private.json').write_text(json.dumps(report,indent=2));print(report)
