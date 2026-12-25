"""Evaluate generic mapped western building silhouettes across 27 frozen
training panoramas. Candidate vertical cap only on generic solids shown
repeatedly intersecting confirmed sky at plausible heights; footprints
unchanged. Evaluate training rays again for sky contradictions and lost
observed-building coverage. No whole-photo holdouts or texture fitting.
"""
import bpy,json,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'west-route-audit-836'
A=np.load(d/'rays-836-private.npz');M=json.load(open(d/'rays-836-private.json'));ray=A['worldRays'];sky=A['sky'];building=A['building']
objs=[];vsets=[];faces=[];ids=[];offset=0
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or bool(o.get('bund_replaced_by_physical',False)) or not o.name.startswith(('solid building ','landmark ')):continue
 V=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='f4')
 if len(V)<3 or V[:,2].max()<6 or V[:,0].mean()>125:continue
 # The visible west ray audit must include landmarks as occluders, but
 # only simple generic building volumes can be edited automatically.
 idx=len(objs);generic=o.name.startswith('solid building ')
 objs.append({'name':o.name,'generic':generic,'lo':V.min(0).tolist(),'hi':V.max(0).tolist(),'vertexCount':len(V)})
 vsets.append(V)
 for f in o.data.polygons:faces.append(tuple(offset+i for i in f.vertices));ids.append(idx)
 offset+=len(V)
ids=np.array(ids,dtype='i4')
def tree_for(caps=None):
 verts=[]
 for i,V in enumerate(vsets):
  if caps and i in caps:
   V=V.copy();lo=objs[i]['lo'][2];hi=objs[i]['hi'][2];V[:,2]=lo+(V[:,2]-lo)*(caps[i]-lo)/(hi-lo)
  verts.extend([Vector(x) for x in V])
 return BVHTree.FromPolygons(verts,faces,all_triangles=False)
def B(x):return Vector((float(x[0]),float(-x[2]),float(x[1])))
# Each ray is world-space; Blender coordinate (X,-Z,Y).
D=[B(x).normalized() for x in ray.reshape(-1,3)]
def run(tree,tag):
 hits=[];heights=[];bs=[];rows=[]
 for i,q in enumerate(M['stations']):
  C=B(q['C']);S=sky[i].ravel();L=building[i].ravel();sel=np.flatnonzero(S|L)
  I=np.full(len(D),-1,dtype='i4');Y=np.full(len(D),np.nan,dtype='f4')
  for k in sel:
   co,no,j,dist=tree.ray_cast(C,D[int(k)],3000.)
   if j is not None:I[k]=ids[j];Y[k]=co.z
  hits.append(I.reshape(sky.shape[1:]));heights.append(Y.reshape(sky.shape[1:]));bs.append(I.reshape(sky.shape[1:])>=0)
  rows.append({'stationM':q['stationM'],'skyContradictions':int(((I>=0)&S).sum()),'buildingHits':int(((I>=0)&L).sum())})
  if i%3==0:print('837',tag,i,rows[-1],flush=True)
 return np.array(hits),np.array(heights),rows
base=tree_for();I,Y,baseRows=run(base,'baseline')
pre=[];caps={}
for idx,q in enumerate(objs):
 if not q['generic']:continue
 v=[]
 for j,r in enumerate(M['stations']):
  mask=(I[j]==idx)&sky[j]
  if mask.sum()<10:continue
  h=Y[j][mask];v.append({'stationM':r['stationM'],'rays':int(mask.sum()),'q10':float(np.percentile(h,10)),'median':float(np.median(h))})
 if len(v)<3 or sum(x['rays'] for x in v)<65 or max(x['stationM'] for x in v)-min(x['stationM'] for x in v)<25:continue
 lo=q['lo'][2];hi=q['hi'][2];size=hi-lo;cap=float(np.percentile([x['q10'] for x in v],25)-.45);delta=hi-cap
 plausible=(size>10 and 2.5<delta<min(22.,size*.36) and cap>lo+8)
 pre.append({'idx':idx,'name':q['name'],'candidateCap':cap,'previousTop':hi,'base':lo,'deltaM':delta,'rays':sum(x['rays'] for x in v),'views':v,'plausible':bool(plausible)})
 if plausible:caps[idx]=cap
pre.sort(key=lambda q:q['rays'],reverse=True)
print('837 candidate solids',len(caps),'observed',len(pre),flush=True)
# Re-run all labelled rays using provisional candidate caps. A building
# ray previously covered must remain covered by some solid; other geometry
# is allowed to occlude. This guards against reducing valid silhouette.
del base
new=tree_for(caps);J,Z,newRows=run(new,'candidate')
checks=[]
for q in pre:
 i=q['idx'];s=(I==i)&sky;b=(I==i)&building;removed=int((s&(J<0)).sum());lost=int((b&(J<0)).sum());hits=int(b.sum())
 q['skyRaysCleared']=removed;q['previousBuildingHits']=hits;q['buildingRaysLost']=lost
 # Require repeated clear improvement and few lost actual-building directions.
 q['stage']=bool(q['plausible'] and removed>=max(30,int(q['rays']*.24)) and lost<=max(15,int(hits*.035)) and removed>=2*max(1,lost))
 if q['stage']:checks.append(q)
report={'trainingCameras':len(M['stations']),'auditedSolidsAndLandmarkMeshes':len(objs),'plausibleCaps':len(caps),'selectedForActualHoldoutTest':len(checks),'baselineSkyContradictions':sum(q['skyContradictions'] for q in baseRows),'provisionalSkyContradictions':sum(q['skyContradictions'] for q in newRows),'baselineBuildingHits':sum(q['buildingHits'] for q in baseRows),'provisionalBuildingHits':sum(q['buildingHits'] for q in newRows),'selected':checks,'repeatedContradictions':pre,'baseRows':baseRows,'provisionalRows':newRows,'limits':'Source training ray audit and simultaneous provisional caps, not measured real heights. Stage only plausible mapped generic objects where clear-sky hit reduction and actual-building coverage pass thresholds. Landmark meshes not edited. Actual independent whole-photo and translated tests required.'}
(d/'route-height-837-private.json').write_text(json.dumps(report,indent=2))
(d/'route-height-837-public.json').write_text(json.dumps({k:v for k,v in report.items() if k not in ['repeatedContradictions','baseRows','provisionalRows','selected']}|{'stagedGenericSolids':[{k:q[k] for k in ['name','candidateCap','previousTop','deltaM','rays','skyRaysCleared','buildingRaysLost']} for q in checks]},indent=2))
print('837',report['selectedForActualHoldoutTest'],report['baselineSkyContradictions'],report['provisionalSkyContradictions'],report['baselineBuildingHits'],report['provisionalBuildingHits'],flush=True)
