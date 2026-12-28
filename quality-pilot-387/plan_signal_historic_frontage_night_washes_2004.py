"""Visual-only source-informed broad architectural washes of existing modeled
historical facade geometry. Licensed public 2014/2026 reference photos as
training appearance evidence, 2025 reserved for actual visual comparison.
No surveyed fixture placement, physical installation, or photometric claim.
Read-only plan using actual scene ray support."""
import bpy,numpy as np,json,re
from pathlib import Path
from mathutils import Vector
from PIL import Image
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';P=R/'heritage-night-public-references';s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();inputs=[('2014','hsbc-customs-combined-fit-derived-private.json','hsbc-customs-2014-luyken.jpg'),('2026','hsbc-customs-contemporary-fit-private.json','bund-2026-dvtor8303.jpg')];groups={};by={}
for label,pose,photo in inputs:
 d=json.load(open(P/pose));C=np.asarray(d['position']);Q=np.asarray(d['frame']);w,h=d['sourceResolution'];f=d['parameters'][3];im=np.asarray(Image.open(P/photo).convert('RGB').resize((w,h))).astype(float)/255;Y,X=np.mgrid[int(h*.20):int(h*.73):3,8:w-8:3];a=im[Y,X];lum=a.mean(-1);mask=(a[...,0]>.46)&(a[...,1]>.22)&(a[...,2]<a[...,0]*.76)&(a[...,0]-a[...,1]<.63)&(lum>.28);X=X[mask];Y=Y[mask];rgb=a[mask];r=np.stack([(X-w/2)/f,(h/2-Y)/f,np.ones_like(X)],-1)@Q.T;r/=np.linalg.norm(r,axis=-1,keepdims=True);hits=0
 for j,ray in enumerate(r):
  ok,p,n,i,o,ma=s.ray_cast(deps,Vector(C),Vector(ray),distance=2400)
  if not ok or not 1<p.z<110 or abs(n.z)>.4 or np.dot(np.array(n),-ray)<.25:continue
  # Only detailed heritage assets, not mapped proxies or generic dark skyline.
  k=re.match(r'landmark (\d+)',o.name)
  if k:key=k.group(1)
  elif o.name.startswith('1651 Asia and Club licensed reference geometry'):key='AsiaClub'
  else:continue
  if o.type!='MESH' or i<0 or i>=len(o.data.polygons):continue
  f0=o.data.polygons[i];m=o.data.materials[f0.material_index];nm=(m.name if m else '').lower()
  if any(k in nm for k in ('dark window','glazing','luminous','dial','glass','roof metal')):continue
  groups.setdefault(key,[]).append((*p,*n,*rgb[j],0 if label=='2014'else 1));hits+=1
 by[label]=hits;print(label,'actual warm heritage stone ray hits',hits,flush=True)
# Plan artistic warm area washes along broad surfaces; ray-check each source
# target and verify actual line of sight from proposed representative position.
lights=[]
for key,g in sorted(groups.items()):
 Z=np.asarray(g);P0=Z[:,:3];N=Z[:,3:6];co=Z[:,6:9];ids=Z[:,9];
 if len(Z)<80:continue
 n=np.median(N,axis=0);n[2]=0;n/=max(np.linalg.norm(n),1e-8);u=np.array([-n[1],n[0],0.]);x=P0@u;lo,hi=np.quantile(x,[.03,.97]);
 # 12m visual bins, overlap intentionally mild; retain source observations only.
 for a in np.arange(lo,hi+.1,12.):
  sel=(x>=a-1)&(x<a+11);K=P0[sel];R0=co[sel]
  if len(K)<24:continue
  q=np.median(K,axis=0);zmed=float(np.median(K[:,2]));bottom=float(np.quantile(P0[:,2],.05));target=q.copy();target[2]=zmed
  point=target+6.5*n;point[2]=max(-2.2,bottom-1.6);v=target-point;d=float(np.linalg.norm(v));
  if not 4<d<45:continue
  # Check the aimed path actually reaches the selected facade region, not a
  # nearby unrelated model or obstructed point; visual plan no geometry change.
  hit,p,nn,ix,o,ma=s.ray_cast(deps,Vector(point),Vector(v/d),distance=d+.5)
  if hit and (p-Vector(target)).length>2.5:continue
  color=np.median(R0,axis=0);lum=float(np.mean(color));energy=float(np.clip(1800*(d/9)**1.4*(.8+lum),1400,6000));lights.append(dict(group=key,point=point.tolist(),target=target.tolist(),supportedRays=int(sel.sum()),sourceCount=len(np.unique(ids[sel])),visualEnergy=energy,sourceEncodedMedian=color.tolist(),distanceM=d))
out=dict(sourceRayCounts=by,groups={k:len(v)for k,v in groups.items()},proposedWashes=lights,limits='Illustrative physical area-light appearance on actual source-supported facade surfaces; precise fixture locations, output, dates and photometry unmeasured. Reserved 2025 not used.')
(R/'historic-frontage-night-wash-plan-private.json').write_text(json.dumps(out,indent=2));print('groups',out['groups'],'proposed washes',len(lights),'counts',by,flush=True)
