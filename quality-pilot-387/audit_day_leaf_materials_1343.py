"""Inventory actual active physical leaf materials and route-local support,
without modifying imported objects. Day material refinement must not alter
night/dusk or any other surface. Aggregate object names/count only."""
import bpy,json,numpy as np,re
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/day-original-foliage-1341'
p.mkdir(exist_ok=True)
def matdata(m):
 if m is None:return None
 v={'name':m.name,'users':m.users,'nodes':[]}
 if m.use_nodes:
  for n in m.node_tree.nodes:
   if n.type=='BSDF_PRINCIPLED':
    a=n.inputs['Base Color'];v['nodes'].append({'type':n.type,'name':n.name,'color':list(a.default_value),'linked':a.is_linked,'inputNode':a.links[0].from_node.name if a.is_linked else None})
   if n.type=='TEX_IMAGE' and n.image:v['nodes'].append({'type':n.type,'name':n.name,'image':n.image.name,'size':list(n.image.size)})
 return v
mats=[m for m in bpy.data.materials if any(x in m.name.lower() for x in ('leaf','leaves','foliage','canopy','jacaranda','tree','hedge','branch','bark'))]
# Count direct local objects and collection-instance names, but no expensive
# evaluated dependency graph or render. All active candidates retained.
rows={};local={}
for o in bpy.data.objects:
 tag=o.name.lower();candidate=any(x in tag for x in ('foliage','canopy','leaf','leaves','tree','hedge','twig'))
 if not candidate:continue
 typ=re.sub(r'\d{3,}(?:\.\d+)?$','',o.name).rstrip('-. 0123456789');rows[typ]=rows.get(typ,0)+1
 if o.type=='EMPTY' and o.instance_type=='COLLECTION':
  X,Y,Z=o.location
  if 35<-Y<150:
   c=o.instance_collection
   if c:
    v=local.setdefault(c.name,{'count':0,'materials':set()});v['count']+=1
    for ob in c.objects:
     if ob.type=='MESH':v['materials'].update(m.name for m in ob.data.materials if m)
 elif o.type=='MESH':
  bb=np.asarray([list(o.matrix_world@Vector(x)) for x in o.bound_box])
  if bb[:,1].min()<-35 and bb[:,1].max()>-150:
   c='direct '+typ;v=local.setdefault(c,{'count':0,'materials':set()});v['count']+=1;v['materials'].update(m.name for m in o.data.materials if m)
for v in local.values():v['materials']=sorted(v['materials'])
for name in {m for v in local.values() for m in v['materials']}:
 m=bpy.data.materials.get(name)
 if m and m not in mats:mats.append(m)
(p/'active-leaf-materials-1343-private.json').write_text(json.dumps({'candidateMaterials':[matdata(m) for m in mats],'objectGroups':rows,'localObjectAndCollectionGroups':local},indent=2))
print('1343 actual material inventory',len(mats),len(local),flush=True)
