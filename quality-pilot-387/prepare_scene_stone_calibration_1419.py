"""Predeclare source training-camera physical ground color calibration crops.
Native color and calibrated radial rectification; dimensions and material
interior masks from measured 3D ground / fixed physical slab pattern.
No appearance-reserve photo accessed. Camera-local training/validation
split frozen before actual rendering. Output photos and poses private.
"""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');s=p/'north-context-1016/active-day-1104/day-coverage-1342/sfm-1349';o=s/'scene-stone-calibration-1419';o.mkdir(exist_ok=True);j=s/'native-joints-1381/rectangle-fit-1382';F=json.load(open(j/'rectangular-joints-1382-public.json'));B=json.load(open(j/'native-stripe-1389-public.json'));q0=json.load(open(s/'fixture-fit-1380/poses-1380-private.json'))['poses'];G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];cv2.setNumThreads(1)
keys=[('old-00','fit'),('new-06','fit'),('old-03','fit'),('old-01','reserve'),('new-13','reserve')]
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
print('schema',F.keys(),flush=True)
th=np.radians(F['orientationDegreesModulo90']);uaxis=np.array([np.cos(th),np.sin(th)]);vaxis=np.array([-np.sin(th),np.cos(th)]);bands=[(q['startVM'],q['endVM']) for q in B['physicalSlabRows'] if q['selectedDark']];rows=[];proof=[]
for key,role in keys:
 name='wp/'+key+'.jpg';q=q0[name];assert key.startswith('old') or q['fixtureCorrectionQualified'];I=cv2.imread(str(s/'images'/name));M=cv2.imread(str(s/'ground-masks-1356'/(name+'.png')),0)
 H,W=I.shape[:2];fx,fy,cx,cy=np.asarray(q['Knormalized'])*[W,H,W,H];K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]);dist=np.r_[q['radial'],0.,0.,0.];I=cv2.undistort(I,K,dist);M=cv2.undistort(M,K,dist)>252
 # Rectify full image then reduce to manageable actual training render.
 # Downsample in linear-free source display domain for fixed benchmark.
 w=768;h=round(H*w/W);I=cv2.resize(I,(w,h),interpolation=cv2.INTER_AREA)[...,::-1];M=cv2.resize(M.astype('u1'),(w,h),interpolation=cv2.INTER_AREA)>0;fx*=w/W;fy*=h/H;cx*=w/W;cy*=h/H;C=np.asarray(q['C']);R=np.asarray(q['R']);Y,X=np.mgrid[:h,:w];ray=np.stack([(X+.5-cx)/fx,(Y+.5-cy)/fy,np.ones_like(X)],-1)@R
 t=(C[1]-gy(C[0],C[2]))/np.maximum(-ray[...,1],.02)
 for k in range(5):
  P=C+ray*t[...,None];t=(C[1]-gy(P[...,0],P[...,2]))/np.maximum(-ray[...,1],.02)
 P=C+ray*t[...,None];uv=P[...,[0,2]];U=uv@uaxis;V=uv@vaxis;M&=(P[...,0]>12.25)&(P[...,0]<27.75)&(P[...,2]>110.2)&(P[...,2]<122.8)&(t>1)&(t<9)&(ray[...,1]<-.12)
 # Avoid joints, stripe transitions, source mask boundary: fixed world coordinates.
 for a,v in zip(F['axes'],[U,V]):
  pitch=a['pitchM'];phase=a['phase'];M&=abs((v/pitch-phase+.5)%1-.5)*pitch>.045
 dark=np.zeros(M.shape,bool);near=np.zeros_like(dark)
 for lo,hi in bands:
  dark|=(V>lo+.10)&(V<hi-.10);near|=(abs(V-lo)<.10)|(abs(V-hi)<.10)
 M&=~near;M=cv2.erode(M.astype('u1'),np.ones((5,5),'u1'))>0
 # Lower fixed crop, avoiding non-ground regions, derived from source
 # masks and not from a candidate render. Fit requires both material groups.
 y0=int(.65*h);x0=0;y1=h;xc=w
 # Source broad radiance distribution can reflect shadow/exposure. Do not
 # classify by candidate render color. Keep robust medians independent.
 Md=(M&dark)[y0:y1];Ml=(M&~dark)[y0:y1];I=I[y0:y1];n0=int(Ml.sum());n1=int(Md.sum())
 if min(n0,n1)<500:print('insufficient',key,n0,n1,flush=True);continue
 Image.fromarray(I).save(o/(key+'-training-ref-private.png'));Image.fromarray(Ml.astype('u1')*255).save(o/(key+'-light-mask.png'));Image.fromarray(Md.astype('u1')*255).save(o/(key+'-dark-mask.png'));rows.append({'case':key,'role':role,'sourceRole':'train','cameraWorldM':list(C),'rotationWorldToCamera':R.tolist(),'fullResolution':[w,h],'cropNativeReducedPx':[x0,y0,xc,y1],'intrinsics':[fx,fy,cx,cy],'lightPixels':n0,'darkPixels':n1,'sourceMedianLightRGB':(np.median(I[Ml],axis=0)/255).tolist(),'sourceMedianDarkRGB':(np.median(I[Md],axis=0)/255).tolist()})
 A=I.copy();A[~(Ml|Md)]=(A[~(Ml|Md)]*.25).astype('u1');proof.append((key,role,Image.fromarray(A)));print(key,role,n0,n1,rows[-1]['sourceMedianLightRGB'],rows[-1]['sourceMedianDarkRGB'],flush=True)
assert len([r for r in rows if r['role']=='fit'])>=2 and len([r for r in rows if r['role']=='reserve'])>=1,rows
(o/'cases-1419-private.json').write_text(json.dumps(rows,indent=2));(o/'source-masks-1419-public.json').write_text(json.dumps({'rows':[{k:v for k,v in r.items() if k not in ('cameraWorldM','rotationWorldToCamera','intrinsics')}for r in rows],'limits':'Source training image rectified and geometrically fixed stone interiors; physical illumination/environment may differ. Separate training-camera reserved color test; whole-photo appearance holdouts untouched.'},indent=2))
im=Image.new('RGB',(768,len(proof)*290),'#202020');dr=ImageDraw.Draw(im)
for i,(key,role,a) in enumerate(proof):a.thumbnail((768,260));im.paste(a,(0,i*290));dr.text((5,i*290+263),key+' '+role+' source static ground interiors',fill='white')
im.save(o/'calibration-source-1419-private.jpg',quality=94)
