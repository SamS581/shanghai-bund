"""Training-only calibrated forward skyline track visibility diagnosis and
walking-eye mesh hit inspection, on isolated complete context. No scene save."""
import bpy,numpy as np,json,runpy,collections
from pathlib import Path
from mathutils import Vector
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene
for stem in ('forward_proxy_cleanup_complete','future_canopy_hull','endpoint_context'):
 print(stem,runpy.run_path(str(root/f'build_signal_original_corridor_{stem}_2004.py'))['build'](),flush=True)
B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-forward-train-cameras-private.json'))};D=json.load(open(R/'original-corridor-sixth-forward-tracks-private.json'));dep=bpy.context.evaluated_depsgraph_get();out=[]
for i,t in enumerate(D):
 for q in t['obs']:
  row=q['row']
  if row not in (150,156,162,165,170):continue
  p=Vector(B@np.asarray(C[row]['cameraLocalM']));target=Vector(t['world']);d=target-p;dist=d.length
  if dist<90:continue
  d.normalize();hit,l,n,ix,obj,M=s.ray_cast(dep,p,d,distance=3000);rec=dict(row=row,track=i,rangeMeasured=dist,hit=bool(hit))
  if hit:rec.update(object=obj.name,faceIndex=ix,distanceActual=(l-p).length,rangeDeltaM=(l-p).length-dist)
  out.append(rec)
g=collections.defaultdict(list)
for q in out:
 if q.get('hit'):g[q['object']].append(q['rangeDeltaM'])
print('forward depth hits',len(out),[(k,len(v),round(float(np.median(v)),1),int((np.asarray(v)<-30).sum())) for k,v in sorted(g.items(),key=lambda x:-len(x[1]))[:20]],flush=True)
# Determine corresponding scene objects in actual walking-eye rendered
# problematic left silhouettes and gray horizon; pixel samples are diagnosis,
# not source fit. No private source coordinates in public metrics.
G=json.load(open(R/'original-corridor-sixth-refined-deck-private.json'));V=np.array(G['vertices']).reshape(-1,31,3);rays=[]
for i in [80,140]:
 p=Vector(V[i,15])+Vector((0,0,1.65));d=Vector(V[min(i+4,len(V)-1),15]-V[max(i-4,0),15]);d.z=-.055;d.normalize();A=d.to_track_quat('-Z','Y').to_matrix()
 for y in [70,110,150,185,225]:
  for x in [20,45,75,110,150,220,300,370,460,550,630,720]:
   dr=A@Vector(((x-384)/512,-(y-256)/512,-1));dr.normalize();hit,l,n,ix,o,M=s.ray_cast(dep,p,dr,distance=3000);rec=dict(stationRow=i,xy=[x,y],hit=bool(hit))
   if hit:rec.update(object=o.name,faceIndex=ix,distanceM=(l-p).length)
   rays.append(rec)
print('walk left/horizon objects',collections.Counter(q.get('object')for q in rays),flush=True)
(R/'original-corridor-sixth-forward-track-visible-depth-audit-private.json').write_text(json.dumps(dict(trackRays=out,walkingRays=rays),indent=2))
