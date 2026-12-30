"""Cache-only extraction of exact existing render-enabled terrain polygons.
No scene save/render, public map origin preserved; private geometry output."""
from pathlib import Path
import bpy,numpy as np,json
P=Path.cwd();s=bpy.context.scene;assert 'integrated-static-cache' in bpy.data.filepath
EXT=(700,1344,3800,2800)
def coll(o,ok=True):
 ok=ok and not o.hide_render;names={x.name for x in o.objects if ok}
 for c in o.children:names.update(coll(c,ok))
 return names
vis=coll(s.collection)
known={'2004 public-map north scenic terrain','1656 continuous graded mapped terrain','mapped far east land actual bank','actual far east retaining shoreline','2004 public-map north scenic wall'}
out=[];others=[]
for o in s.objects:
 if o.type!='MESH' or o.hide_render or o.name not in vis:continue
 if not any(k in o.name.lower() for k in ('terrain','land','paving','ground','shore','bank','retaining')):continue
 bounds=np.array([tuple(o.matrix_world@__import__('mathutils').Vector(v)) for v in o.bound_box])
 if bounds[:,0].max()<EXT[0]-5 or bounds[:,0].min()>EXT[2]+5 or bounds[:,1].max()<EXT[1]-5 or bounds[:,1].min()>EXT[3]+5:continue
 # Ground objects only; projected vegetation or buildings are not terrain duplicates.
 if o.name not in known and not any(k in o.name.lower() for k in ('terrain','ground','land plane','paving')):others.append(dict(name=o.name,bounds=[bounds.min(0).tolist(),bounds.max(0).tolist()]));continue
 if len(o.modifiers):raise RuntimeError('Terrain modifiers require evaluated mesh review')
 V=np.empty(len(o.data.vertices)*3,dtype=np.float32);o.data.vertices.foreach_get('co',V);M=np.array(o.matrix_world);V=V.reshape(-1,3)@M[:3,:3].T+M[:3,3];faces=[]
 for f in o.data.polygons:
  a=V[list(f.vertices)]
  if a[:,0].max()<EXT[0]-5 or a[:,0].min()>EXT[2]+5 or a[:,1].max()<EXT[1]-5 or a[:,1].min()>EXT[3]+5:continue
  area=abs(float(np.sum(a[:,0]*np.roll(a[:,1],-1)-np.roll(a[:,0],-1)*a[:,1])))*.5
  if area<1e-7:continue
  faces.append(a.tolist())
 mat=[]
 for m in o.data.materials:
  if m is None:continue
  p=next((n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None) if m.use_nodes else None
  mat.append(dict(name=m.name,baseColor=list(p.inputs['Base Color'].default_value) if p else list(m.diffuse_color),roughness=float(p.inputs['Roughness'].default_value) if p else None))
 out.append(dict(name=o.name,faces=faces,nativeBounds=[V.min(0).tolist(),V.max(0).tolist()],materials=mat))
 print(o.name,len(faces),flush=True)
assert any(x['name']=='2004 public-map north scenic terrain' and x['faces'] for x in out)
(P/'north-native-existing-terrain-footprints-private.json').write_text(json.dumps(dict(objects=out,other_context_objects=others,limits='Render-enabled cache-only terrain geometry projected for exact anti-overlap clipping. No later overlays or scene update.'),separators=(',',':')))
