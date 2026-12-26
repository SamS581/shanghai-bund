"""Audit identical shared world geometry in separately saved day/dusk/night scenes.
No photographic pixels or source person identities are exported."""
import bpy,numpy as np,hashlib,json,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493'
O=J/'signal-shared-geometry-1719'
paths={'day':O/'signal-shared-day-1719.blend','dusk':O/'signal-shared-dusk-1719.blend','night':O/'signal-shared-night-1719.blend'}
EXACT={'1651 Signal Tower source-constrained','1656 continuous graded mapped terrain','1729 main measured canopy physical leaves','1732 main source-supported continuous inner foliage','1732 OPTIONAL inferred main supporting stem and forks','1732 OPTIONAL inferred small ground patch under main stem'}
PREFIX=('1712 measured','1718 ','1733 anonymous source-density visitor')
def qhash(a):
 a=np.asarray(a,dtype='float64');return hashlib.sha256(np.rint(a*1e5).astype('<i8').tobytes()).hexdigest()
def mesh_sig(o):
 me=o.data;a=np.empty(len(me.vertices)*3,dtype=np.float32);me.vertices.foreach_get('co',a);a=a.reshape(-1,3)
 T=np.asarray(o.matrix_world,dtype=float);world=a@T[:3,:3].T+T[:3,3]
 counts=np.empty(len(me.polygons),dtype=np.int32);me.polygons.foreach_get('loop_total',counts)
 verts=np.empty(len(me.loops),dtype=np.int32);me.loops.foreach_get('vertex_index',verts)
 return {'worldVertexHash1e5':qhash(world),'topologySHA256':hashlib.sha256(counts.astype('<i4').tobytes()+verts.astype('<i4').tobytes()).hexdigest(),'vertices':len(a),'polygons':len(me.polygons)}
def digest_scene():
 s=bpy.context.scene
 out={}
 for o in s.objects:
  if o.name not in EXACT and not o.name.startswith(PREFIX):continue
  if o.type=='MESH':
   out[o.name]=mesh_sig(o);out[o.name]['visible']=not o.hide_render
  elif o.instance_collection:
   c=o.instance_collection;out[o.name]={'matrixHash1e5':qhash(np.array(o.matrix_world)),'collection':c.name,'instanceMeshes':sum(1 for d in c.all_objects if d.type=='MESH'),'instanceVertices':sum(len(d.data.vertices) for d in c.all_objects if d.type=='MESH'),'visible':not o.hide_render}
 return out
rep={'limits':'Quantized geometry world positions at 10 micrometre, polygon connectivity and root transform/collection counts only. Matching geometry is not final photorealism, collision validation, motion capture or survey. Day/dusk/night materials may intentionally differ.','modes':{},'comparison':{}}
for mode,path in paths.items():
 assert path.is_file(),path
 bpy.ops.wm.open_mainfile(filepath=str(path))
 rep['modes'][mode]=digest_scene()
 (O/'shared-mode-geometry-audit-public.json').write_text(json.dumps(rep,indent=2))
ref=rep['modes']['dusk']
for mode,data in rep['modes'].items():
 diff={}
 for k in sorted(ref.keys()|data.keys()):
  a,b=ref.get(k),data.get(k)
  if a==b:continue
  if a and b and 'collection'in a and 'collection'in b:
   a=a.copy();b=b.copy();a.pop('collection');b.pop('collection')
   if a==b:continue  # append may suffix names but transform and counts must agree
  diff[k]={'dusk':a,'other':b}
 rep['comparison'][mode]={'matched':len(ref.keys()&data.keys())-len([k for k in diff if k in ref and k in data]),'missing':list(ref.keys()-data.keys()),'extra':list(data.keys()-ref.keys()),'differences':diff}
(O/'shared-mode-geometry-audit-public.json').write_text(json.dumps(rep,indent=2))
print({k:{'matched':v['matched'],'differences':len(v['differences'])}for k,v in rep['comparison'].items()})
