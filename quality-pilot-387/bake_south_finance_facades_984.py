"""Fixed world-space native façade texture atlas candidate from calibrated
multi-view training images. Primary actual 285m source, require consistent
building labels and color in at least one other training view. Unobserved
texels transparent; no invented façade color. Night window state inferred
from dusk source, not a separate measured night survey."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
from scipy.ndimage import minimum_filter
cv2.setNumThreads(1)
p=Path('quality-pilot-387/south-finance-981');r=json.load(open(p/'crown-profile-983-public.json'));V={q['name']:q for q in json.load(open(p/'views-981-private.json'))}
train=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
A=np.array(r['frontAxisXZ']);B=np.array(r['inwardAxisXZ']);L=np.array(r['frontLeftWorldM'])[[0,2]];R=np.array(r['frontRightWorldM'])[[0,2]];bodyY=r['bodyRoofY'];depth=r['inferredDepthM']
src=[]
for k in ['train-285','train-235','train-191','train-150','train-100']:
 q=V[k];C=np.array(q['C']);rr=np.array(q['R']);F=q['F'];H,W=q['shape'];im=np.asarray(Image.open(p/(k+'-private.png')).convert('RGB'));pose=min(train,key=lambda q:np.linalg.norm(np.array(q['cameraLocalM'])-C));assert np.linalg.norm(np.array(pose['cameraLocalM'])-C)<.01
 # Reproject original frozen source semantic building mask into crop.
 yy,xx=np.mgrid[:H,:W];ray=np.stack(((xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)),axis=-1)@rr;ray=ray@np.array(pose['rotationCameraToWorld']);ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
 U=np.mod(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi),1.);Wv=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
 lab=np.asarray(Image.open(Path('capture/train')/(pose['id']+'-labels.png')));lh,lw=lab.shape;Bmask=minimum_filter((lab==2).astype('u1'),size=3,mode=('nearest','wrap'))>0
 mask=Bmask[np.clip((Wv*lh).astype(int),0,lh-1),(U*lw).astype(int)%lw]
 src.append((k,C,rr,F,im,mask))
out=[]
for name,a,b in [('front',R,L),('right',R,R+B*depth)]:
 h,w=1024,416;yy,xx=np.mgrid[:h,:w];u=(xx+.5)/w;v=1-(yy+.5)/h
 P=a+(b-a)*u[...,None];Y=-3.4+(bodyY+3.4)*v
 P=np.stack([P[...,0],Y,P[...,1]],axis=-1)
 colors=[];masks=[]
 for k,C,Q,F,im,mask in src:
  V=(P-C)@Q.T;xy=V[...,:2]/np.maximum(V[...,2,None],.01)*F+np.array(im.shape[:2][::-1])/2-.5
  u0,v0=xy[...,0].astype('f4'),xy[...,1].astype('f4')
  c=cv2.remap(im,u0,v0,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
  m=cv2.remap(mask.astype('u1'),u0,v0,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
  good=(V[...,2]>0)&(u0>2)&(u0<im.shape[1]-3)&(v0>2)&(v0<im.shape[0]-3)&m
  colors.append(c.astype('f4')/255.);masks.append(good)
 c0=colors[0];ok=[]
 for c,m in zip(colors[1:],masks[1:]):
  delta=np.mean(np.abs(c-c0),axis=-1)
  ok.append(m&(delta<.115))
 n=np.sum(ok,axis=0);valid=masks[0]&(n>=2)
 # Small coherent speckles removed; do not fill unsupported holes.
 ncc,lab,stats,cent=cv2.connectedComponentsWithStats(valid.astype('u1'),8);keep=np.zeros(ncc,bool);keep[1:]=stats[1:,4]>=160;valid=keep[lab]
 # Any lower sections cannot be independently seen behind other city/foliage.
 valid &= Y>25.
 col=np.uint8(np.clip(c0*255+.5,0,255));alpha=np.uint8(valid)*255;Image.fromarray(np.dstack([col,alpha])).save(p/(name+'-native-984-rgba.png'))
 Yc=c0@np.array([.2126,.7152,.0722]);blur=cv2.GaussianBlur(Yc,(0,0),7);light=np.clip((Yc-blur-.07)/.24,0,1)*valid
 # Only bright localized observed structures (window/sign) allowed to glow.
 Image.fromarray(np.uint8(light*255)).save(p/(name+'-dusk-light-mask-984.png'))
 out.append({'face':name,'aXZ':a.tolist(),'bXZ':b.tolist(),'bodyBottomM':-3.4,'bodyTopM':bodyY,'texture':name+'-native-984-rgba.png','lightMask':name+'-dusk-light-mask-984.png','corroboratedTexels':int(valid.sum()),'coverage':float(valid.mean()),'primarySource':'train-285','corroborationReferenceCount':len(src)-1})
rep={'faces':out,'limits':'Original 2026 training photo sample values on approximate measured front and inferred side geometry, not synthesized. Source agreement rejects many lower and occluded areas. Day/night appearance transfer only inferred; no actual render yet.'};(p/'facade-984-public.json').write_text(json.dumps(rep,indent=2));print(rep)
