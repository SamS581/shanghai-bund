"""Bounded physical palette correction on corroborated plain mapped facade
faces. Preserve existing texture variation, topology and relief.
No use of reserved photographs in the color fit."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'northern-proxy-source-palette-fit-private.json'));o=bpy.data.objects['1651 mapped city proxy context'];m=o.data;V=np.asarray([tuple(o.matrix_world@v.co)for v in m.vertices]);
 def digest():return hashlib.sha256(np.asarray([tuple(o.matrix_world@v.co)for v in m.vertices],dtype='<f4').tobytes()+np.asarray([k for f in m.polygons for k in f.vertices],dtype='<i4').tobytes()).hexdigest()
 before=digest();count=0
 for k,d in D['faces'].items():
  f=m.polygons[int(k)];X=V[list(f.vertices)];assert X.shape==np.asarray(d['vertices']).shape and np.max(np.abs(X-d['vertices']))<.0005
  old=m.materials[f.material_index]
  if old is None or not old.use_nodes or not old.name.startswith('1651 mapped facade proxy'):continue
  mat=old.copy();mat.name=old.name+' observed facade palette '+k;N,L=mat.node_tree.nodes,mat.node_tree.links;pr=[n for n in N if n.type=='BSDF_PRINCIPLED']
  if not pr:continue
  ratio=d['boundedColorRatio']
  for p in pr:
   base=p.inputs['Base Color'];mul=N.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1;mul.inputs[2].default_value=(*ratio,1)
   if base.is_linked:L.new(base.links[0].from_socket,mul.inputs[1])
   else:mul.inputs[1].default_value=base.default_value
   L.new(mul.outputs[0],base)
  m.materials.append(mat);f.material_index=len(m.materials)-1;count+=1
 assert count>5 and before==digest()
 return dict(physicalFaces=count,geometryChanged=False,limits=D['limits'])
