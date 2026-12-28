"""Audit proposed distant decorative lantern locations against actual ground,
existing fixture meshes and water. No changes to the scene."""
from pathlib import Path
import numpy as np,json
import bpy
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';P=R/'heritage-night-public-references';D=json.load(open(P/'distant-lamp-single-source-estimates-private.json'));s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();fixtures=[]
for o in bpy.context.scene.objects:
 if o.type!='MESH' or o.hide_render or not any(k in o.name.lower()for k in('lamp','lantern','lightpost','light post')):continue
 if 'landmark ' in o.name.lower() or not len(o.data.vertices):continue
 V=np.array([tuple(o.matrix_world@Vector(v))for v in o.bound_box]);fixtures.append(dict(name=o.name,bounds=[V.min(0).tolist(),V.max(0).tolist()]))
accepted=[];rejected=[]
for q in D['candidateMatches']:
 p=np.asarray(q['worldTop']);loc=Vector((p[0],p[1],p[2]+10));g=None;hits=[]
 for _ in range(40):
  ok,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=25)
  if not ok:break
  hits.append(dict(name=o.name,z=float(l.z)))
  if n.z>.55 and any(k in o.name.lower()for k in('upper path','upper promenade','upper deck','promenade paving','mapped terrain','public bank','public northern','bank ribbon','raised bank')):
   g=l;break
  loc=l+Vector((0,0,-.02))
 near=[]
 for f in fixtures:
  a,b=np.array(f['bounds']);c=(a+b)/2;dist=np.linalg.norm(c[:2]-p[:2])
  if dist<3:near.append((f['name'],float(dist)))
 r=dict(**q,ground=None if g is None else list(g),heightM=None if g is None else float(p[2]-g.z),nearExisting=near,hits=hits[:4])
 if g is not None and 1.8<=p[2]-g.z<=5.2 and not near:accepted.append(r)
 else:rejected.append(r)
out=dict(fixtures=fixtures,accepted=accepted,rejected=rejected,limits='Single-source and map estimated associations, actual physical upper deck ray support and spacing against existing fixtures. Distant scenery only, not a walkable extension.')
(P/'distant-lamp-ground-audit-private.json').write_text(json.dumps(out,indent=2));print('fixtures',len(fixtures),'accepted',len(accepted),'rejected',len(rejected),flush=True)
for r in accepted:print(np.round(r['worldTop'],2),round(r['heightM'],2),r['hits'][0],flush=True)
