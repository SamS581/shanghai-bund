"""Actual training-only semantic sky/building ray audit of old geometry in
the completed context scene. Identify evidence-backed silhouette conflicts,
not automatic removals. All exact rays and coordinates remain private."""
import bpy,numpy as np,json,runpy,collections
from pathlib import Path
from mathutils import Vector
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene
for stem in ('forward_proxy_cleanup_complete','future_canopy_hull','endpoint_context'):
 print(stem,runpy.run_path(str(root/f'build_signal_original_corridor_{stem}_2004.py'))['build'](),flush=True)
D=json.load(open(R/'original-corridor-sixth-forward-sky-ray-tests-private.json'));dep=bpy.context.evaluated_depsgraph_get();G=collections.defaultdict(list)
for q in D:
 p=Vector(q['origin']);kind=q['kind'];row=q['row']
 for pix,d in zip(q['pixels'],q['directions']):
  direction=Vector(d);h,l,n,ix,o,M=s.ray_cast(dep,p,direction,distance=3000)
  if not h:continue
  name=o.name
  if kind=='sky' or ('landmark' in name.lower() or 'north' in name.lower() or 'proxy context' in name.lower()):
   G[name].append(dict(row=row,kind=kind,xy=pix,faceIndex=ix,world=list(l),distanceM=(l-p).length))
out=[]
for k,v in sorted(G.items(),key=lambda x:-len([a for a in x[1]if a['kind']=='sky'])):
 sky=[a for a in v if a['kind']=='sky'];b=[a for a in v if a['kind']=='building']
 if not sky:continue
 o=bpy.data.objects.get(k)
 if not o or o.type!='MESH':continue
 coords=np.asarray([list(o.matrix_world@x.co)for x in o.data.vertices]);lo=coords.min(0);hi=coords.max(0);sr={x['row']for x in sky};br={x['row']for x in b}
 rec=dict(object=k,vertices=len(coords),faces=len(o.data.polygons),skyRays=len(sky),buildingRays=len(b),skyViews=len(sr),buildingViews=len(br),boundsMin=lo.tolist(),boundsMax=hi.tolist(),skyZRange=[float(min(x['world'][2]for x in sky)),float(max(x['world'][2]for x in sky))],buildingZRange=[float(min(x['world'][2]for x in b)),float(max(x['world'][2]for x in b))] if b else [],observations=v)
 out.append(rec)
 if rec['skyRays']>=10:print({a:b for a,b in rec.items()if a not in ('observations','boundsMin','boundsMax')},flush=True)
(R/'original-corridor-sixth-forward-sky-conflict-audit-private.json').write_text(json.dumps(out,separators=(',',':')))
