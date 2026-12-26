"""Fixed north/east Customs surface atlas from the calibrated May 2025 CC0
close photo. Source no longer appearance holdout for this candidate. Reserve
2014 and opposite-bank source colors elsewhere. Source masks avoid foliage,
street fixtures and projected relief from other surfaces."""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'customs-cc0-night-1165';out=d/'atlas-1167';out.mkdir(exist_ok=True)
Q=json.load(open(d/'registration-1165-private.json'));m=json.load(open(p/'customs-front-661/main-facade-663-report-private.json'));b=json.load(open(p/'customs-front-661/main-body-corners-671-private.json'));f=json.load(open(p/'customs-front-661/window-axes-662-private.json'));ns=json.load(open(p/'customs-side-672/north-side-axes-673-private.json'));C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);n0,n1=b['alongRangeM'];e0,e1=ns['rearEMedian'],b['cornerPlaneOffsetM'];y0,y1=b['heightRangeM'];axes=np.array(f['windowStripWorldM'])[:,0][:,[0,2]];uu=(axes-C)@N
img=np.asarray(Image.open(p/'north-night-context-1158/context-original-09.jpg').convert('RGB'));h,w=img.shape[:2]
P=np.array([q['projected'] for q in Q['points']]);U=np.array([q['observed'] for q in Q['points']]);K=Q['K'][0][0]
def project(X):
 Z=(X-np.array(Q['cameraWorldM']))@np.array(Q['R']).T;u=Z[...,:2]/Z[...,2:3];u*=1+Q['radialK1']*np.sum(u*u,axis=-1,keepdims=True);return u*K+[750,500]
def lin(s):return np.where(s<.04045,s/12.92,((s+.055)/1.055)**2.4)
def srgb(v):return np.clip(np.where(v<=.0031308,v*12.92,1.055*np.maximum(v,0)**(1/2.4)-.055),0,1)
old=p/'customs-night-flank-909'
polys={'east':[(328,596),(571,551),(566,703),(548,726),(505,721),(487,729),(451,725),(426,717),(399,723),(376,715),(350,723),(330,717)],'north':[(572,550),(701,572),(699,643),(683,652),(685,674),(669,695),(654,712),(624,705),(610,736),(580,742),(568,713)]}
rows={}
for face,(W,H) in {'east':(1536,650),'north':(1024,650)}.items():
 lo,hi=(n0,n1) if face=='east' else (e0,e1)
 u,v=np.meshgrid(np.linspace(lo,hi,W),np.linspace(y1,y0,H));xz=C+(u[...,None]*N+e1*E if face=='east' else u[...,None]*E+n1*N);X=np.stack([xz[...,0],v,xz[...,1]],-1);uv=project(X)
 if face=='east':
  # Tiny residual correction across measured window columns. Reserve
  # landmarks were excluded from camera fit; exclude them from correction too.
  idx=[i for i in range(7) if Q['points'][i]['role']=='training']
  for k in range(2):uv[...,k]+=np.interp(u.ravel(),uu[idx],(U-P)[idx,k]).reshape(u.shape)
 else:
  fac=np.clip((e1-u)/(e1-ns['windowEOffsetsM'][0]),0,1);uv+=fac[...,None]*(U[9]-P[9])
 rgb=cv2.remap(img,(uv[...,0]*w/1500).astype('f4'),(uv[...,1]*h/1000).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).astype('f4')/255
 mask=np.zeros((1000,1500),'u1');cv2.fillPoly(mask,[np.array(polys[face],'i4')],1);mask=cv2.erode(mask,np.ones((5,5),'u1'));valid=cv2.remap(mask,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_NEAREST)>0
 # Remove black foliage or high saturated colored temporary bloom. Dark
 # windows are retained separately, so black mask applies only near lower zone.
 valid&=(v>y0+.35)&(v<y1-.4)
 valid&=~((rgb.max(axis=2)<.13)&(uv[...,1]>690))
 alpha=np.clip(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/12.,0,1)
 priorPath=old/('east-detail-night-911-rgba.png' if face=='east' else 'north-side-night-911-rgba.png');prior=np.array(Image.open(priorPath).resize((W,H),Image.Resampling.LANCZOS)).astype('f4')/255 if priorPath.is_file() else np.zeros((H,W,4),'f4')
 R=lin(rgb);A=lin(prior[...,:3]);good=(alpha>.7)&(prior[:,:,3]>.7)&(rgb.max(2)<.96)&(rgb.max(2)>.25)&(prior[:,:,:3].max(2)>.25)
 gain=np.clip(np.median(A[good],axis=0)/np.maximum(np.median(R[good],axis=0),.02),.42,1.8) if good.sum()>100 else [1.,1.,1.]
 # Maintain comparable apparent exposure with previous independent 2025
 # reference, not arbitrary brightening; limit suppression of photo's real
 # warm-lit columns and dark gaps.
 color=srgb(np.clip(R*np.array(gain),0,1))
 imgOut=np.dstack([(color*255+.5).astype('u1'),(alpha*255+.5).astype('u1')]);Image.fromarray(imgOut).save(out/f'{face}-2025-night-1167-rgba.png')
 rows[face]={'alongRangeM':[lo,hi],'heightRangeM':[y0,y1],'qualifiedTexels':int((alpha>.5).sum()),'coverage':float((alpha>.5).mean()),'priorOverlapTexels':int(good.sum()),'linearColorExposureGain':np.asarray(gain).tolist(),'priorImageAvailable':priorPath.is_file(),'sourcePolygon':polys[face]}
rep={'faces':rows,'source':'https://commons.wikimedia.org/wiki/File:The_Bund_by_night_20250503-2.jpg','limits':'Registered real May 2025 CC0 night atlas; exposure matched using prior independent field only when recovered, otherwise native source exposure retained. No source below foreground foliage. Candidate not independently validated yet; this photo is training-only if atlas selected.'}
(out/'report-1167-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
proof=Image.new('RGB',(1240,400),'#222');dr=ImageDraw.Draw(proof)
for i,face in enumerate(('east','north')):
 im=Image.open(out/f'{face}-2025-night-1167-rgba.png');im.thumbnail((620,370));proof.paste(im,(620*i,0),im.getchannel('A'));dr.text((620*i+5,376),face+' | actual registered photo',fill='white')
proof.save(out/'proof-1167-private.jpg',quality=95)
