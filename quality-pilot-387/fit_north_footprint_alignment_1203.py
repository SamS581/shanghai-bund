"""Test bounded footprint translation/scale with stereo height constraints
where uniform roof and stepped visual hull failed. Fit source silhouettes
on five training cameras and validate two other training cameras without
using whole-photo reserves. Existing mapped geometry is retained unless
strong net support and stereo consistency qualify."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p0=Path('quality-pilot-387');src=(p0/'fit_white_panel_heights_1200.py').read_text();exec(compile(src.split('trials=[];selected={}')[0],'1200 shared training and raster','exec'))
targets=[25,101,110,90];result=[];selected={}
for i in targets:
 orig=D[i];V=np.asarray(orig['V'],dtype='f4');c=np.mean(V[:,[0,2]],axis=0);top=float(V[:,1].max());hull=cv2.convexHull(V[:,[0,2]].astype('f4')).reshape(-1,2)
 nearMask=np.array([cv2.pointPolygonTest(hull,tuple(map(float,x)),True)>=-10 for x in P[:,[0,2]]]);PC=P[nearMask];originalInside=np.array([cv2.pointPolygonTest(hull,tuple(map(float,x)),False)>=0 for x in PC[:,[0,2]]]);Y=PC[originalInside,1];nOriginal=len(Y);q90=float(np.percentile(Y,90)) if len(Y) else top;minTop=min(top,max(8,q90-2))
 A=raster(current,train);alltrials={}
 def trial(dx,dz,scale,h):
  key=(round(dx,2),round(dz,2),round(scale,3),round(h,2))
  if key in alltrials:return alltrials[key]
  v=V.copy();v[:,[0,2]]=(v[:,[0,2]]-c)*scale+c+[dx,dz];v[v[:,1]>0,1]=h
  poly=cv2.convexHull(v[:,[0,2]].astype('f4')).reshape(-1,2);inside=np.array([cv2.pointPolygonTest(poly,tuple(map(float,x)),False)>=0 for x in PC[:,[0,2]]]);stereoInside=int(np.sum(inside&(PC[:,1]<h+5)));stereoPrior=int(np.sum(originalInside&(PC[:,1]<top+5)))
  if stereoPrior>=15 and stereoInside<.85*stereoPrior:
   rr={'parameters':list(key),'stereoInside':stereoInside,'stereoPrior':stereoPrior,'objective':-1e9,'qualified':False,'rejected':'stereo support loss'};alltrials[key]=rr;return rr
  cand={'object':orig['object'],'V':v.tolist(),'F':orig['F'],'method':'bounded training silhouette alignment, stereo support protected'}
  B=raster({**current,i:cand},train);rows=score(B,A,i,train);f=aggregate(rows,fitkeys);ch=aggregate(rows,checkkeys);obj=f['falseSkyRemoved']-3*max(0,f['buildingOverlapLost'])-2*(abs(dx)+abs(dz))-20*abs(scale-1)
  qualify=(f['falseSkyRemoved']>80 and ch['falseSkyRemoved']>30 and f['buildingOverlapLost']<=max(30,.02*f['priorBuildingOverlap']) and ch['buildingOverlapLost']<=max(30,.025*ch['priorBuildingOverlap']))
  rr={'parameters':list(key),'stereoInside':stereoInside,'stereoPrior':stereoPrior,'fit':f,'check':ch,'objective':obj,'qualified':bool(qualify),'geom':cand};alltrials[key]=rr;return rr
 # Coordinate-descent bounded footprint shift; no huge geometry relocation.
 best=trial(0,0,1.,top)
 for dx in [-12,0,12]:
  for dz in [-12,0,12]:
   x=trial(dx,dz,1.,top)
   if x['objective']>best['objective']:best=x
 for _ in range(2):
  x,z,s,h=best['parameters'];tests=[(x+dx,z,s,h) for dx in [-6,6]]+[(x,z+dz,s,h) for dz in [-6,6]]+[(x,z,s+ds,h) for ds in [-.08,.08]]+[(x,z,s,hh) for hh in [max(minTop,top-12),max(minTop,top-5),top]]
  for x,z,s,h in tests:
   if abs(x)>18 or abs(z)>18 or not .84<=s<=1.16:continue
   q=trial(x,z,s,h)
   if q['objective']>best['objective']:best=q
 good=[q for q in alltrials.values() if q['qualified'] and 'geom'in q];chosen=max(good,key=lambda x:x['objective'],default=None)
 if chosen:
  current[i]=chosen['geom'];selected[i]=chosen['geom'];print('1203 selected',i,chosen['parameters'],chosen['fit'],chosen['check'],flush=True)
 result.append({'id':i,'object':orig['object'],'originalStereoPoints':nOriginal,'trials':[{k:v for k,v in q.items() if k!='geom'} for q in alltrials.values()],'selected':chosen['parameters'] if chosen else None})
A=raster({int(k):v for k,v in G.items()},Q);B=raster(current,Q);ids=list(selected);metrics=[]
for q in Q:
 key=q['name'];sky,building=maps[key];prev=A[key];now=B[key];M=np.isin(prev,ids)|np.isin(now,ids);metrics.append({'case':key,'role':q['role'],'priorFalseSkyTarget':int((sky&M&(prev>=0)).sum()),'candidateFalseSkyTarget':int((sky&M&(now>=0)).sum()),'priorTotalBuildingOverlap':int((building&(prev>=0)).sum()),'candidateTotalBuildingOverlap':int((building&(now>=0)).sum())})
(d/'footprint-1203-private.json').write_text(json.dumps({str(k):v for k,v in selected.items()},indent=2));(d/'footprint-1203-public.json').write_text(json.dumps({'trials':result,'independentGeometryComparison':metrics,'selectedObjects':ids,'limits':'Approximate bounded corrections, training semantic silhouette and stereo support. Whole-photo diagnostic metrics computed after selection, not fitted. No survey or actual rendering claim.'},indent=2));print('1203 done',ids,metrics,flush=True)
