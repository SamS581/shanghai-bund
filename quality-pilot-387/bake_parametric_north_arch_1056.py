"""Training-only UV atlas for extruded northern crown candidate 1049.
Keep exact solid volume, qualify native texels by visibility, training
silhouette erosion, and robust multi-view color support. No reserve pixels."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
from scipy.ndimage import gaussian_filter
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'arch-1056-atlas';d.mkdir(exist_ok=True)
r=json.load(open(p/'parametric-arch-1049-public.json'))['parameters'];V={q['name']:q for q in json.load(open(p/'views-1016-private.json')) if q['role']=='train'};polys=json.load(open(p/'arch-hull-1028-public.json'))['trainingPolygons']
C0=np.array([r['centerX'],r['baseY'],r['centerZ']]);w,h,dep=r['width'],r['archHeight'],r['depth'];yaw=np.deg2rad(r['yawDegrees']);a=np.array([np.cos(yaw),0,np.sin(yaw)]);b=np.array([-np.sin(yaw),0,np.cos(yaw)]);up=np.array([0,1,0]);shape=r['archProfileExponent']
W,H=320,224;uu=(np.arange(W)+.5)/W;vv=(np.arange(H)+.5)/H;U,T=np.meshgrid(uu,vv)
t0=np.arcsin(np.clip(2*U-1,-1,1));inside=T<=np.cos(t0)**shape
F=C0+(U-.5)[...,None]*w*a+T[...,None]*h*up+dep/2*b
theta=(U-.5)*np.pi
R=C0+(w/2)*np.sin(theta)[...,None]*a+h*np.cos(theta)[...,None]**shape*up+(T-.5)[...,None]*dep*b
# tangent derivative in arch plane; outward normal points away from center.
dx=w/2*np.cos(theta);dy=-h*shape*np.sin(theta)*np.maximum(np.cos(theta),1e-5)**(shape-1)
N=(-dy[...,None]*a+dx[...,None]*up);N/=np.maximum(np.linalg.norm(N,axis=-1,keepdims=True),1e-8)
surfaces=[('front',F,np.broadcast_to(b,F.shape),inside),('curve',R,N,np.ones((H,W),bool))]
report=[]
for name,P,norm,mask in surfaces:
 A=[];G=[];weights=[]
 for k,q in V.items():
  im=np.asarray(Image.open(p/(k+'-private.png')).convert('RGB'))
  H0,W0=q['shape'];C=np.asarray(q['C']);A0=(P-C)@np.asarray(q['R']).T;U0=A0[...,:2]/A0[...,2,None]*q['F']+np.array([W0,H0])/2
  m0=Image.new('L',(W0,H0));ImageDraw.Draw(m0).polygon([tuple(q) for q in polys[k]],fill=255);m0=cv2.erode(np.asarray(m0),np.ones((3,3),'u1'))
  D=C-P;cos=np.sum(D*norm,axis=-1)/np.maximum(np.linalg.norm(D,axis=-1),1e-8)
  g=cv2.remap(m0,U0[...,0].astype('f4'),U0[...,1].astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
  g&=mask&(cos>.13)&(A0[...,2]>0)
  color=cv2.remap(im,U0[...,0].astype('f4'),U0[...,1].astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype('f4')/255
  # Blue sky and washed-out edge values are not accepted.
  g&=~((color[...,2]>color[...,0]+.085)&(color[...,2]>color[...,1]+.055)&(color.mean(-1)>.55))
  A.append(color);G.append(g);weights.append(np.where(g,cos/np.maximum(A0[...,2]/600,1e-3)**2,0.))
 A=np.stack(A);G=np.stack(G);weights=np.stack(weights);names=list(V);med=np.ma.median(np.ma.array(A,mask=np.broadcast_to(~G[...,None],A.shape)),axis=0).filled(0)
 err=np.mean(np.abs(A-med[None]),-1);good=G&(err<.11);count=good.sum(0);weight=weights*good
 # Freeze one whole-face source rather than changing source per texel
 # as dynamic office lights vary. Secondary fill only where primary
 # has no geometry/silhouette observation, supported by two others.
 scores=np.sum(weights,axis=(1,2));i=int(np.argmax(scores));others=np.sum(G,axis=0)-G[i];delta=np.mean(np.abs(A-A[i][None]),axis=-1)
 shared=np.sum((delta<.19)&G,axis=0)-G[i]
 primary=G[i]&(shared>=1)&mask
 avg=np.sum(A*weight[...,None],axis=0)/np.maximum(weight.sum(0)[...,None],1e-8)
 fill=(~G[i])&(count>=2)&mask
 valid=primary|fill;C=np.where(primary[...,None],A[i],avg)
 alpha=np.where(valid,np.minimum(1,gaussian_filter(valid.astype('f4'),.8)*1.5),0.)
 # Pixel row 0 corresponds to low y/negative depth; invert for Blender UV.
 rgba=np.concatenate([C,alpha[...,None]],-1);Image.fromarray(np.uint8(np.clip(rgba[::-1]*255,0,255))).save(d/(name+'-1056-rgba-private.png'))
 report.append({'surface':name,'validTexels':int(valid.sum()),'eligibleTexels':int(mask.sum()),'coverage':float(valid.sum()/max(1,mask.sum())),'minAgreeingViews':2,'primarySource':names[i],'primaryTexels':int(primary.sum()),'secondaryFillTexels':int(fill.sum()),'medianAgreementCount':float(np.median(count[valid])) if valid.any() else None})
 print(report[-1],flush=True)
(d/'atlas-1056-public.json').write_text(json.dumps({'surfaces':report,'resolution':[W,H],'limits':'Training-only native color projected on proposed 1049 parametric geometry, not a measured independent 3D surface. Unsupported rear/side surface remains inferred. No reserve images used or final render selected.'},indent=2))
