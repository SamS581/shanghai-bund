"""Diagnose source-trained fixed tower fronts against older visible scene
geometry. Use only triangulated training feature rays and interior sampled
plane rays with source native multiview agreement; do not delete geometry.
Transparent material hits flagged separately. Actual independent evaluation
needed for any later correction.
"""
import bpy,numpy as np,json,runpy,collections,math
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';s=bpy.context.scene
for stem in ('forward_proxy_cleanup_complete','future_canopy_hull','endpoint_context','forward_sky_conflict_cleanup'):
 v=runpy.run_path(str(root/f'build_signal_original_corridor_{stem}_2004.py'))['build']();print(stem,flush=True)
D=json.load(open(R/'original-corridor-sixth-tower-face-prep-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-forward-train-cameras-private.json'))};Track=json.load(open(R/'original-corridor-sixth-forward-tracks-private.json'));dep=bpy.context.evaluated_depsgraph_get();records=[];positive=collections.defaultdict(list)
# Preserve independent positive measured track evidence on any apparent
# occluder. Unmatched projected plane sample alone is not proof of removal.
for i,t in enumerate(Track):
 for q in t['obs']:
  if q['row'] not in C:continue
  cam=Vector(B@np.asarray(C[q['row']]['cameraLocalM']));target=Vector(t['world']);d=target-cam;dist=d.length
  if dist<75:continue
  hit,l,n,ix,o,M=s.ray_cast(dep,cam,d.normalized(),distance=3000)
  if hit and abs((l-cam).length-dist)<7:positive[(o.name,ix)].append(dict(track=i,row=q['row']))
# Sample points from convex fan triangles of actual bounded front polygons.
for q in D:
 if not q['selected']:continue
 V=np.asarray(q['vertices']);P=[]
 for k in range(1,len(V)-1):
  a,b,c=V[0],V[k],V[k+1];area=np.linalg.norm(np.cross(b-a,c-a))*.5
  if area<.5:continue
  n=int(np.clip(np.ceil(math.sqrt(area)/5),3,9))
  for i in range(1,n):
   for j in range(1,n-i):P.append(a+(b-a)*i/n+(c-a)*j/n)
 for i,target in enumerate(P):
  for row in (148,152,156,160,165,170):
   cam=Vector(B@np.asarray(C[row]['cameraLocalM']));d=Vector(target)-cam;dist=d.length;hit,l,n,ix,o,M=s.ray_cast(dep,cam,d.normalized(),distance=dist+15.)
   if not hit:continue
   delta=(l-cam).length-dist;ev=o.evaluated_get(dep);m=ev.data.materials[ev.data.polygons[ix].material_index] if ev.type=='MESH' and ix<len(ev.data.polygons)and len(ev.data.materials) else None;transparent=bool(m and m.use_nodes and any(n.type=='BSDF_TRANSPARENT'for n in m.node_tree.nodes));records.append(dict(tower=q['name'],row=row,sample=i,object=o.name,faceIndex=ix,rangeDeltaM=delta,transparentMaterial=transparent,positiveTrackSupport=positive.get((o.name,ix),[])))
G=collections.defaultdict(list)
for q in records:
 if q['rangeDeltaM']<-10 and not q['transparentMaterial']:G[q['object']].append(q)
for o,rec in sorted(G.items(),key=lambda z:-len(z[1])):print(o,len(rec),len({x['row']for x in rec}),round(float(np.median([x['rangeDeltaM']for x in rec])),1),len({x['faceIndex']for x in rec}),sum(bool(x['positiveTrackSupport'])for x in rec),flush=True)
(R/'original-corridor-sixth-tower-occlusion-audit-private.json').write_text(json.dumps(dict(records=records,limits='Diagnostic projected source training planes and measured positive source-track evidence only; no geometry changed. Plane geometry approximate; transparent hits flagged. No verified occluder removal.'),indent=2))
