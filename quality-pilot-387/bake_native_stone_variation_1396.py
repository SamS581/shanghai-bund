"""Train-only native spatial stone variation, separated from measured
physical joints and dark/bright slab palette. Use improved ground poses,
two geographic source stations and matched material classification.
No repeated photo seam or direct emissive ground overlay. Camera-level
geometry reserve evaluates variation against a flat per-slab baseline."""
import json,numpy as np,cv2
from pathlib import Path
from scipy.ndimage import gaussian_filter
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');root=p/'north-context-1016/active-day-1104';d=root/'day-coverage-1342/sfm-1349';o=d/'native-joints-1381/rectangle-fit-1382/stone-relative-1396';o.mkdir(exist_ok=True);cv2.setNumThreads(1)
J=json.load(open(o.parent/'phase-poses-1384-private.json'))['poses'];R=json.load(open(o.parent/'native-stripe-1389-public.json'));Q=json.load(open(o.parent/'rectangular-joints-1382-public.json'));G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];D={q['name']:q for q in json.load(open(d/'input-1349-private.json'))};old={q['id']:root/'original-day-ground-1334'/q['filename'] for q in json.load(open(root/'original-day-ground-1334/manifest-private.json'))};new={q['id']:d.parent/'promenade-original-1348'/q['file'] for q in json.load(open(d.parent/'promenade-original-1348/manifest-original-1348-private.json')) if q['role']=='train-candidate'}
keys=sorted({q['name'] for q in Q['rows']});train={q['name'] for q in Q['rows'] if q['role']=='fit'}
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
step=.035;x0,z0,x1,z1=R['boundsXZ'];X,Z=np.meshgrid(np.arange(x0+step/2,x1,step),np.arange(z0+step/2,z1,step));P=np.stack([X,gy(X,Z),Z],-1);theta=Q['orientationRadians'];U=X*np.cos(theta)+Z*np.sin(theta);V=-X*np.sin(theta)+Z*np.cos(theta);dark=np.zeros(X.shape,bool)
for b in R['physicalSlabRows']:
 if b['selectedDark']:dark|=(V>=b['startVM'])&(V<b['endVM'])
edges=[]
for ax,C in zip(Q['axes'],[U,V]):edges.append(abs((C/ax['pitchM']-ax['phase']+.5)%1-.5)*ax['pitchM'])
interior=(edges[0]>.085)&(edges[1]>.085)
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
maps=[];masks=[];groups=[];rows=[]
for key in keys:
 q=J[key];id=D[key]['id'];f=old[id] if id in old else new[id];im=cv2.imread(str(f));m=cv2.imread(str(d/'ground-masks-1356'/(key+'.png')),0);H,W=im.shape[:2];assert (W,H)==(4032,3024)
 A=(P-np.array(q['C']))@np.array(q['R']).T;z=A[...,2];v=A[...,:2]/np.maximum(z[...,None],.05);r=(v*v).sum(-1);k1,k2=q['radial'];v*=1+k1*r[...,None]+k2*r[...,None]**2;fx,fy,cx,cy=np.array(q['Knormalized'])*[W,H,W,H];u=(v[...,0]*fx+cx-.5).astype('f4');v=(v[...,1]*fy+cy-.5).astype('f4');rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR)[...,::-1].astype('f4')/255;ma=cv2.remap(m,(u+.5)/2-.5,(v+.5)/2-.5,cv2.INTER_NEAREST)>0;duz,dux=np.gradient(u);dvz,dvx=np.gradient(v);tr=dux**2+duz**2+dvx**2+dvz**2;det=(dux*dvz-duz*dvx)**2;smin=np.sqrt(np.maximum((tr-np.sqrt(np.maximum(tr*tr-4*det,0)))/2,0));gray=rgb@np.array([.2126,.7152,.0722]);ok=ma&interior&(z>1.5)&(z<14)&(smin>.8)&(gray>.20)&(gray<.67)&(rgb.max(-1)-rgb.min(-1)<.17);ok=cv2.erode(ok.astype('u1'),np.ones((3,3),'u1'))>0
 L=lin(rgb);out=np.ones_like(L);valid=np.zeros_like(ok);stats={}
 for flag in (False,True):
  k=ok&(dark==flag)
  if k.sum()<400:continue
  # Source-specific reference interior median, reject incompatible
  # shade/color class before computing bounded linear variation.
  ys=gray[k];med=float(np.median(ys));sigma=max(.035,1.4826*np.median(abs(ys-med)));mm=k&(abs(gray-med)<min(.095,2.5*sigma));ref=np.median(L[mm],axis=0);rel=np.clip(L/np.maximum(ref,.025),.72,1.28);weight=gaussian_filter(mm.astype('f4'),2.0);smooth=np.stack([gaussian_filter(rel[...,i]*mm,2.0)/np.maximum(weight,1e-5) for i in range(3)],-1);good=mm&(weight>.65);out[good]=smooth[good];valid|=good;stats[str(flag)]={'samples':int(good.sum()),'sourceMedianSRGB':np.median(rgb[mm],axis=0).tolist()}
 maps.append(out);masks.append(valid);groups.append(0 if q['C'][0]<19 else 1);rows.append({'name':key,'role':'fit' if key in train else 'geometry-reserve','group':groups[-1],'classStats':stats});print(rows[-1],flush=True)
maps=np.array(maps);masks=np.array(masks);groups=np.array(groups);T=np.array([i for i,k in enumerate(keys) if k in train]);H=np.array([i for i,k in enumerate(keys) if k not in train]);best=np.full(X.shape,100.,'f4');chosen=np.ones((*X.shape,3),'f4');n=np.zeros(X.shape,'u1')
pairs=[]
for i in T[groups[T]==0]:
 for j in T[groups[T]==1]:
  diff=abs(maps[i]-maps[j]).mean(-1);overlap=masks[i]&masks[j];ok=overlap&(diff<.055);pairs.append({'a':keys[i],'b':keys[j],'overlapPixels':int(overlap.sum()),'compatiblePixels':int(ok.sum())});take=ok&(diff<best);best[take]=diff[take];chosen[take]=(maps[i,take]+maps[j,take])*.5;n+=ok
ok=best<100
if ok.sum()<=100:
 rep={'qualified':False,'crossStationSupportedM2':float(ok.sum()*step*step),'pairs':pairs,'sourceRows':rows,'limits':'Strict cross-station source interior color consistency insufficient. No candidate texture created or selected.'};(o/'stone-relative-1396-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);raise SystemExit
# Require cross-date color agreement where texture variation is nontrivial.
# Keep spatial field only inside observed interiors; no fill.
metrics=[]
for i in H:
 valid=ok&masks[i];a=abs(maps[i,valid]-1).mean();b=abs(maps[i,valid]-chosen[valid]).mean();metrics.append({'name':keys[i],'samples':int(valid.sum()),'flatSlabRelativeMAE':float(a),'candidateRelativeMAE':float(b),'reductionPct':float(100*(1-b/max(a,1e-8)))})
print(metrics,flush=True)
a=np.uint8(np.clip(cv2.distanceTransform(ok.astype('u1'),cv2.DIST_L2,3)/3,0,1)*255);# encode 1.0 as half range, native relative multiplier not source image
im=np.dstack([np.uint8(np.clip(chosen/2,0,1)*255+.5),a]);Image.fromarray(im).save(o/'stone-relative-1396-private.png');proof=Image.fromarray(np.uint8(np.clip((chosen-1)*1.8+.5,0,1)*255));proof.thumbnail((800,800));proof.save(o/'stone-relative-1396-private.jpg',quality=94)
rep={'geometryReservedCameraMetrics':metrics,'crossStationSupportedM2':float(ok.sum()*step*step),'multiplePairSupportedM2':float((n>=2).sum()*step*step),'gridM':step,'boundsXZ':[x0,z0,x0+X.shape[1]*step,z0+X.shape[0]*step],'sourceRows':rows,'limits':'Relative physical stone color modulation only; source-independent slab interiors, no direct photographic albedo or joints. Independent geometry camera maps compare to per-slab flat reference. Actual appearance reserve render not performed.'};(o/'stone-relative-1396-public.json').write_text(json.dumps(rep,indent=2))
