"""Native fixed-world crown texture with manually traced conservative primary source mask for measured 983/985 contour.
Known calibrated 2026 training views only; one primary source, corroborated
semantic building color and front-facing geometry in two additional views.
Unseen back remains physical mesh material. Source sky excluded."""
import json,numpy as np,cv2
from PIL import Image
from pathlib import Path
from scipy.ndimage import minimum_filter
cv2.setNumThreads(1)
p=Path('quality-pilot-387/south-finance-981');r=json.load(open(p/'crown-profile-983-public.json'));V={q['name']:q for q in json.load(open(p/'views-981-private.json'))};T=np.array(r['frontAxisXZ']);B=np.array(r['inwardAxisXZ']);C0=np.array(r['crownCenterXZ']);body=r['bodyRoofY'];bulb=r['bulbY'];prof=[(body,r['profile'][0]['radius'])]+[(q['y'],q['radius']) for q in r['profile']]+[(bulb-.5,.8),(bulb+.5,.55)]
W,H=1024,512;yy,xx=np.mgrid[:H,:W];u=(xx+.5)/W;v=1-(yy+.5)/H;y=body+v*(bulb+.5-body);radius=np.interp(y,[q[0] for q in prof],[q[1] for q in prof]);ang=2*np.pi*u;c=np.sign(np.cos(ang))*np.abs(np.cos(ang))**.66;s=np.sign(np.sin(ang))*np.abs(np.sin(ang))**.66
xz=C0+radius[...,None]*(c[...,None]*T+s[...,None]*B);P=np.stack([xz[...,0],y,xz[...,1]],-1)
# Derive exact continuous surface normals with the same orientation as 985
# angular mesh; source only uses genuinely visible front-facing texture.
du=np.roll(P,-1,axis=1)-np.roll(P,1,axis=1);dv=np.gradient(P,axis=0);N=np.cross(du,dv);ref=xz-C0;sgn=np.sign(N[...,0]*ref[...,0]+N[...,2]*ref[...,1]);N*=sgn[...,None];N/=np.maximum(np.linalg.norm(N,axis=-1,keepdims=True),1e-8)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];src=[]
for k in ['train-285','train-235','train-191','train-150','train-100','train-59']:
 q=V[k];C=np.array(q['C']);R=np.array(q['R']);F=q['F'];h,w=q['shape'];a=np.asarray(Image.open(p/(k+'-private.png')).convert('RGB'))
 pose=min(poses,key=lambda t:np.linalg.norm(np.array(t['cameraLocalM'])-C));assert np.linalg.norm(np.array(pose['cameraLocalM'])-C)<.01
 ray=P-C;D=np.linalg.norm(ray,axis=-1);face=np.sum(N*(-ray),axis=-1)/np.maximum(D,.01);w0=ray@R.T;xy=w0[...,:2]/np.maximum(w0[...,2,None],.01)*F+[w/2-.5,h/2-.5]
 u0,v0=xy[...,0].astype('f4'),xy[...,1].astype('f4');color=cv2.remap(a,u0,v0,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype('f4')/255.
 ra=ray@np.array(pose['rotationCameraToWorld']);U=np.mod(np.arctan2(ra[...,0],-ra[...,2])/(2*np.pi),1.);V0=.5-np.arcsin(np.clip(ra[...,1]/np.maximum(D,.01),-1,1))/np.pi
 lab=np.asarray(Image.open(Path('capture/train')/(pose['id']+'-labels.png')));lh,lw=lab.shape;lab=minimum_filter((lab==2).astype('u1'),size=3,mode=('nearest','wrap'))>0
 ok=lab[np.clip((V0*lh).astype(int),0,lh-1),(U*lw).astype(int)%lw]&(face>.22)&(w0[...,2]>0)&(u0>2)&(u0<w-3)&(v0>2)&(v0<h-3)
 
 if k=='train-285':
  # Conservative primary crown-only polygon from native training image.
  # Sky is explicitly excluded; lower parapet and sign are not crown.
  polygon=np.array([(375,138),(367,141),(363,149),(361,155),(352,163),(351,174),(345,179),(342,185),(335,192),(332,198),(332,204),(325,209),(321,216),(320,224),(315,228),(317,231),(336,231),(350,229),(350,222),(397,222),(398,228),(417,228),(420,222),(416,215),(411,207),(413,201),(407,193),(405,186),(403,180),(398,174),(398,166),(391,160),(389,154),(386,148),(381,142)],np.int32)
  manual=np.zeros((h,w),'u1');cv2.fillPoly(manual,[polygon],1);manual=cv2.erode(manual,np.ones((3,3),'u1'))
  ok &= cv2.remap(manual,u0,v0,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
 src.append((k,color,ok,face))
counts=[];valid=[]
for i,(k,c,m,f) in enumerate(src):
 n=np.zeros(m.shape,np.uint8)
 for j,(_,cc,mm,ff) in enumerate(src):
  if i!=j:n+=mm&(np.mean(np.abs(c-cc),axis=-1)<.115)
 good=m&(n>=1);valid.append(good);counts.append(good.sum())
idx=0;k,c,m,_=src[idx];good=valid[idx]
# source silhouette confidence, and small isolated islands removed.
nc,lab,st,_=cv2.connectedComponentsWithStats(good.astype('u1'),8);keep=np.zeros(nc,bool);keep[1:]=st[1:,4]>=100;good=keep[lab];alpha=np.minimum(cv2.distanceTransform(good.astype('u1'),cv2.DIST_L2,3)/3,1.)
out=np.dstack([np.uint8(np.clip(c*255+.5,0,255)),np.uint8(alpha*255)]);out[~good]=0;Image.fromarray(out).save(p/'crown-native-1005-rgba.png')
rep={'primary':k,'trainingViews':len(src),'sourceAgreementTexels':int(good.sum()),'atlasSize':[W,H],'entireCrownCoverage':float(good.mean()),'candidatePrimaryCounts':[{'view':v[0],'corroboratedTexels':int(n)} for v,n in zip(src,counts)],'limits':'Resampled native photo pixels on measured/inferred crown. Back/unobserved sections not filled; manual conservative primary crown silhouette and single source plus one other color/semantic corroborating view, exact source registration not guaranteed. Dusk-only candidate.'};(p/'crown-native-1005-public.json').write_text(json.dumps(rep,indent=2));print(rep)
