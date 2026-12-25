"""Fixed physical night atlas: 2013/2014 close training captures provide
high-frequency facade/partial side detail. 2025 east radiance remains the
low-frequency color reference; unseen areas remain transparent.
2014 evaluation-only photographs excluded from baking."""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'customs-night-flank-909';Q=json.load(open(d/'camera-910-private.json'));m=json.load(open(p/'customs-front-661/main-facade-663-report-private.json'));b=json.load(open(p/'customs-front-661/main-body-corners-671-private.json'));f=json.load(open(p/'customs-front-661/window-axes-662-private.json'));ns=json.load(open(p/'customs-side-672/north-side-axes-673-private.json'));ss=json.load(open(p/'customs-side-672/south-side-strip-675-private.json'))
C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);n0,n1=b['alongRangeM'];e0,e1=ns['rearEMedian'],b['cornerPlaneOffsetM'];y0,y1=b['heightRangeM'];axes=np.array(f['windowStripWorldM'])[:,0][:,[0,2]];uu=(axes-C)@N
def project(q,X):
 v=(X-np.array(q['C']))@np.array(q['R']).T
 return v[...,:2]/v[...,2:3]*q['focalPx']+[750,500]
def mapping(face,W,H):
 if face=='east':lo,hi=n0,n1
 else:lo,hi=e0,e1
 u,v=np.meshgrid(np.linspace(lo,hi,W),np.linspace(y1,y0,H))
 xz=C+(u[...,None]*N+e1*E if face=='east' else u[...,None]*E+(n1 if face=='north' else n0)*N)
 X=np.stack([xz[...,0],v,xz[...,1]],-1)
 return u,v,X,lo,hi
# polygons cover only visible material, allowing 2013/2014 illumination but
# not overlapping building, flag, foliage, street fixtures. Measured side
# strip is the sole reliable opening; farther rear is occluded.
POLY={
('north-train','east'):[(469,707),(699,642),(686,908),(478,924)],
('south-train','east'):[(330,550),(669,670),(665,906),(318,858)],
('north-train','north'):[(699,642),(773,651),(764,906),(686,908)],
('south-train','south'):[(260,573),(330,550),(318,858),(258,851)]}
# Source projection residuals interpolated across measured window axes.
# On side, use nearest visible opening to locally compensate for recess;
# this requires no world-plane translation or camera-facing image.
results={}
def bake(key,face,W,H):
 q=Q[key];assert q['accepted'] and q['role']=='training colors only'
 u,v,X,lo,hi=mapping(face,W,H);uv=project(q,X)
 U=np.array(q['observationsPx']);P=np.array(q['projectedPx'])
 if face=='east':
  # Exact wall texture has no relief shift outside columns; residual at
  # measured window strip controls is small and applied smoothly.
  for k in range(2):uv[...,k]+=np.interp(u.ravel(),uu,(U[:7]-P[:7])[:,k]).reshape(u.shape)
 else:
  # Offset the physical plane projection toward the observed recess at
  # its measured along axis. Keep the front corner anchored.
  a0=ns['windowEOffsetsM'][0] if face=='north' else ss['stripEOffsetM'];yt=ns['topY'] if face=='north' else ss['topY'];z=C+E*a0+N*(n1 if face=='north' else n0);raw=project(q,np.array([z[0],yt,z[1]]));delta=U[9]-raw
  fac=np.clip((e1-u)/(e1-a0),0,1)
  uv+=fac[...,None]*delta
 im=np.asarray(Image.open(d/q['file']).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(uv[...,0]*w/1500).astype('f4'),(uv[...,1]*h/1000).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
 mask=np.zeros((1000,1500),'u1');cv2.fillPoly(mask,[np.array(POLY[(key,face)],'i4')],1);mask=cv2.erode(mask,np.ones((5,5),'u1'));valid=cv2.remap(mask,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_NEAREST)>0
 # Explicitly avoid foreground light heads/traffic objects in 2014 crop.
 if face=='east':
  if key=='north-train':valid &= ~((uv[...,0]>580)&(uv[...,0]<635)&(uv[...,1]>865))
  else:valid &= ~((uv[...,0]>355)&(uv[...,0]<410)&(uv[...,1]>840))
 # Fade low areas with foliage, and avoid painting unknown visible sky.
 valid &= (v>=y0+.3)&(v<=y1-.35)
 alpha=np.clip(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/8.,0.,1.)
 return rgb,alpha,lo,hi
W,H=1280,600
A,ma,lo,hi=bake('north-train','east',W,H);B,mb,_,_=bake('south-train','east',W,H)
# Choose the source with stronger sloped face sampling; use the second
# source only to fill transparent gaps. Preserve old radiance separately.
q=np.where((mb>ma)[...,None],B,A);alpha=np.maximum(ma,mb)
modern=np.asarray(Image.open(p/'customs-side-672/east-body-night-680-rgba.png').resize((W,H),Image.Resampling.LANCZOS)).astype('f4')/255
# 2025 night appearance controls low-frequency color; old high-resolution
# luminance contributes only detail, not a wholesale change in lighting era.
gray=cv2.cvtColor(q,cv2.COLOR_RGB2GRAY).astype('f4')/255.;al=alpha.astype('f4');blur=cv2.GaussianBlur(gray*al,(0,0),3.3)/np.maximum(cv2.GaussianBlur(al,(0,0),3.3),.025)
detail=np.clip((gray+.045)/(blur+.045),.68,1.44)
out=np.clip(modern[...,:3]*detail[...,None]**.85,0,1)
alpha*=modern[...,3];Image.fromarray(np.dstack([(out*255).astype('u1'),(alpha*255).astype('u1')])).save(d/'east-detail-night-911-rgba.png')
# Also save uncalibrated old source atlas for evidence. Not selected.
Image.fromarray(np.dstack([q,(np.maximum(ma,mb)*255).astype('u1')])).save(d/'east-historical-night-911-rgba.png')
results['east']={'alongRangeM':[lo,hi],'heightRangeM':[y0,y1],'supportedHighDetailTexels':int((alpha>.5).sum()),'coverage':float((alpha>.5).mean()),'source':'2013/2014 archive high-frequency luma plus 2025 modern color, not a direct modern texture'}
for face,key in [('north','north-train'),('south','south-train')]:
 rgb,a,L,Hr=bake(key,face,960,600);X=rgb.astype('f4')/255.
 # Original sources are actual old night radiance. Conservative
 # warm adjustment to match 2025 color intent, not measured 2025 side.
 lin=X**2.2;lin=np.clip(lin*np.array([1.08,.95,.71]),0,1);X=lin**(1/2.2)
 Image.fromarray(np.dstack([(X*255).astype('u1'),(a*255).astype('u1')])).save(d/(face+'-side-night-911-rgba.png'))
 results[face]={'alongRangeM':[L,Hr],'heightRangeM':[y0,y1],'visibleSideTexels':int((a>.5).sum()),'coverage':float((a>.5).mean()),'source':key,'limits':'partial side, western extents occluded; 2013/14 historic radiance, slight modern warm inference'}
(d/'atlas-911-public.json').write_text(json.dumps(results,indent=2));print(results)
g=Image.new('RGB',(1800,430),'#222222')
for i,name in enumerate(['east-detail-night-911-rgba.png','north-side-night-911-rgba.png','south-side-night-911-rgba.png']):
 im=Image.open(d/name);im.thumbnail((600,400));g.paste(im,(i*600,0),im.getchannel('A'))
g.save(d/'atlas-911-proof-private.jpg',quality=94)
