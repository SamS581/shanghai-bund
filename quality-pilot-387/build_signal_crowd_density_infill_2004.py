"""Static anonymous scanned visitor infill on physically supported route
edge positions. Existing licensed collection assets, no identity transfer."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'night-crowd-density-infill-plan-private.json'));A=json.load(open(R/'night-crowd-instance-layout-audit-private.json'));em={q['name']:q for q in A['empties']};s=bpy.context.scene
 offset={}
 for q in A['instances']:
  p=q['parent']
  if p not in em:continue
  e=em[p];a=e['collection'];sc=e['scale'][2]
  offset.setdefault(a,[]).append((q['bounds'][0][2]-e['location'][2])/sc)
 col=bpy.data.collections.new('2004 optional source-density anonymous visitor infill');s.collection.children.link(col)
 names=[]
 for i,q in enumerate(D['positions']):
  asset=bpy.data.collections.get(q['collection']);assert asset is not None
  name=f'2004 optional night source-density visitor {i:02}';o=bpy.data.objects.new(name,None);col.objects.link(o);o.instance_type='COLLECTION';o.instance_collection=asset
  x,y,z=q['position'];sc=q['scale'];off=float(np.median(offset[q['collection']]));o.location=(x,y,z-off*sc);o.rotation_euler.z=q['rotationZ'];o.scale=(sc,sc,sc);names.append(name)
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();actual={}
 for inst in deps.object_instances:
  if not inst.parent or inst.parent.name not in names or inst.object.type!='MESH':continue
  z=min((inst.matrix_world@Vector(v)).z for v in inst.object.bound_box);actual[inst.parent.name]=min(actual.get(inst.parent.name,1e9),z)
 assert len(actual)==len(names),(len(actual),len(names))
 errors=[abs(actual[n]-D['positions'][i]['position'][2])for i,n in enumerate(names)]
 assert max(errors,default=0)<.065,max(errors)
 return dict(newVisitors=len(names),distinctCollections=len(set(q['collection']for q in D['positions'])),maxGroundingErrorM=max(errors,default=0),limits=D['limits'])
