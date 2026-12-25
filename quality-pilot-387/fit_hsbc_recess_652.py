"""Estimate the historic portico's back-wall depth from independently
registered TRAIN images. Explicit masks exclude shafts, occluders and the
outer facade; compare normalized native image luminance in the aperture.
No held-out photo is read. Depth is an estimated planar constraint, not a scan."""
import json, numpy as np, cv2
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/hsbc-front-646');r=json.load(open(p/'portico-fit-647-private.json'))
C=np.array(r['centerXZ']);a=np.deg2rad(r['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);sp=r['equalColumnSpacingM'];lo=r['shaftBottomY'];hi=r['shaftTopY']
# conservative opening interiors, excluding bright lamps, column edges and truck
masks={
135:[[(645,740),(655,740),(654,844),(646,844)],[(708,744),(726,742),(722,840),(713,842)],[(773,736),(783,736),(777,820),(767,820)]],
160:[[(653,735),(678,735),(674,798),(650,798)],[(716,735),(745,735),(744,797),(712,797)],[(781,733),(805,733),(807,833),(778,827)]],
190:[[(663,735),(684,735),(680,842),(658,842)],[(726,735),(749,735),(745,839),(724,839)],[(787,738),(813,738),(809,843),(787,843)]],
220:[[(681,732),(697,732),(699,826),(682,826)],[(731,737),(748,737),(749,817),(733,817)],[(778,739),(800,742),(799,825),(780,826)]],
250:[[(694,733),(708,733),(709,805),(696,805)],[(735,737),(747,737),(744,790),(735,790)],[(774,741),(786,740),(788,807),(774,807)]],
280:[[(707,729),(719,730),(718,782),(707,782)],[(736,735),(747,735),(747,784),(736,784)],[(764,739),(776,739),(775,786),(764,786)]]}
man={int(s['key'].split('-')[1]):s for s in json.load(open(p/'manifest.json'))['sources']}
sources=[]
for k,polys in masks.items():
 s=man[k];im=np.asarray(Image.open(p/(s['key']+'.jpg')).convert('RGB'),dtype='f4')/255;H,W=im.shape[:2];mask=np.zeros((H,W),'u1');cv2.fillPoly(mask,[np.array(x,dtype='i4') for x in polys],255)
 lum=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
 # use stable local structural texture instead of exposure differences
 mu=cv2.GaussianBlur(lum,(0,0),2.5);sig=np.sqrt(np.maximum(cv2.GaussianBlur(lum**2,(0,0),2.5)-mu**2,0))
 z=(lum-mu)/np.maximum(sig,.028)
 sources.append((k,s,im,mask,z))
width=3*sp+2.4;height=hi-lo
x=np.linspace(-width/2,width/2,380,dtype='f4');y=np.linspace(hi,lo,260,dtype='f4');xx,yy=np.meshgrid(x,y)
def project(depth):
 XZ=C-E*depth+N*xx[...,None];W3=np.stack([XZ[...,0],yy,XZ[...,1]],-1)
 Z=[];RGB=[];M=[]
 for k,s,im,mask,z in sources:
  R=np.asarray(s['rotationWorldToCamera']);c=np.asarray(s['cameraWorldM']);q=(W3-c)@R.T;K=s['intrinsicsNormalized'];u=(q[...,0]/q[...,2]*K[0]+K[2])*im.shape[1];v=(q[...,1]/q[...,2]*K[1]+K[3])*im.shape[0];u=u.astype('f4');v=v.astype('f4')
  m=cv2.remap(mask,u,v,cv2.INTER_NEAREST)>0
  Z.append(cv2.remap(z,u,v,cv2.INTER_LINEAR));RGB.append(cv2.remap(im,u,v,cv2.INTER_LINEAR));M.append(m)
 return np.stack(Z),np.stack(RGB),np.stack(M)
def score(Z,M,idx):
 vals=[]
 for i in idx:
  for j in idx:
   if j<=i:continue
   m=M[i]&M[j]
   if m.sum()<120:continue
   zz=np.abs(Z[i]-Z[j]);a=Z[i][m];b=Z[j][m]
   vals.append((int(m.sum()),float(np.mean(np.minimum(zz[m],2))),float(np.corrcoef(a,b)[0,1])))
 if not vals:return None
 # report weighted robust score plus correlation, support
 w=np.array([v[0] for v in vals]);return dict(pairs=len(vals),samples=int(w.sum()),error=float(np.average([v[1] for v in vals],weights=w)),correlation=float(np.average([v[2] for v in vals],weights=w)))
rows=[]; depths=np.arange(.6,5.81,.15)
for dep in depths:
 Z,RGB,M=project(dep);rr=score(Z,M,list(range(len(sources))))
 if rr:rows.append(dict(depthM=float(dep),**rr))
# avoid artificially low scores from rare overlap
supported=[q for q in rows if q['samples']>max(x['samples'] for x in rows)*.55]
best=min(supported,key=lambda q:q['error']);print('best',best,'lowest correlation score',max(supported,key=lambda q:q['correlation']))
loo=[]
for k in range(len(sources)):
 rr=[]
 for dep in depths:
  Z,RGB,M=project(dep);q=score(Z,M,[i for i in range(len(sources)) if i!=k])
  if q:rr.append(dict(depthM=float(dep),**q))
 eligible=[q for q in rr if q['samples']>max(x['samples'] for x in rr)*.55];z=min(eligible,key=lambda q:q['error']);loo.append(dict(excluded=sources[k][0],**z))
dep=best['depthM'];Z,RGB,M=project(dep);with_count=M.sum(0);vals=np.where(M[...,None],RGB,np.nan);import warnings
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(vals,axis=0);dis=np.nanmedian(np.abs(vals-med[None]),axis=(0,3))
valid=(with_count>=2)&(dis<.12);alpha=np.clip(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/3.,0,1)
rgba=np.concatenate([np.nan_to_num(med),alpha[...,None]],-1);Image.fromarray(np.clip(rgba*255,0,255).astype('u1'),'RGBA').save(p/'recess-652-observed-rgba.png')
report={'best':best,'leaveOneCameraOut':loo,'sweep':rows,'texelsWithTwoOrMore':int((with_count>=2).sum()),'physicalAreaSupportedM2':float(valid.mean()*width*height),'totalRectangularAreaM2':float(width*height),'physicalDimensionsM':[width,height],'limits':'Training-only conservative opening masks; approximate single planar back-wall depth, occluded or side-return pixels can bias the minimum. Only multi-source supported texture shown. No held-out result or exact geometry claim.'}
(p/'recess-fit-652-private.json').write_text(json.dumps(report,indent=2));print('LOO',loo,'area',report['physicalAreaSupportedM2'])
