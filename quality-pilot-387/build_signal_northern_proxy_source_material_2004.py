"""Bounded physical facade color transfer to actual mapped context faces.
Preserve mesh vertices, topology, existing UVs and relief; observed mask
selects only corroborated source colors. Not a backdrop or exact survey."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(mode='dusk',strength=.72):
 D=json.load(open(R/'northern-proxy-facade-source-atlas-private.json'));o=bpy.data.objects['1651 mapped city proxy context'];m=o.data;V=np.asarray([tuple(o.matrix_world@v.co)for v in m.vertices]);
 def digest():return hashlib.sha256(np.asarray([tuple(o.matrix_world@v.co)for v in m.vertices],dtype='<f4').tobytes()+np.asarray([k for f in m.polygons for k in f.vertices],dtype='<i4').tobytes()).hexdigest()
 before=digest();uv=m.uv_layers.new(name='physical corroborated proxy facade UV');T=bpy.data.images.load(str(R/'northern-proxy-facade-source-atlas-private.png'),check_existing=True);T.pack();M=bpy.data.images.load(str(R/'northern-proxy-facade-source-mask-private.png'),check_existing=True);M.colorspace_settings.name='Non-Color';M.pack();mats={};count=0
 for k,d in D['faces'].items():
  f=m.polygons[int(k)];X=V[list(f.vertices)];assert X.shape==np.asarray(d['vertices']).shape and np.max(np.abs(X-d['vertices']))<.0005
  old=m.materials[f.material_index]
  if old is None or not old.use_nodes:continue
  key=old.name
  if key not in mats:
   mat=old.copy();mat.name=old.name+' observed proxy source facade '+mode;N,L=mat.node_tree.nodes,mat.node_tree.links;pr=[n for n in N if n.type=='BSDF_PRINCIPLED'];
   if not pr:continue
   U=N.new('ShaderNodeUVMap');U.uv_map=uv.name;t=N.new('ShaderNodeTexImage');t.image=T;t.extension='CLIP';b=N.new('ShaderNodeTexImage');b.image=M;b.extension='CLIP';L.new(U.outputs['UV'],t.inputs['Vector']);L.new(U.outputs['UV'],b.inputs['Vector']);mult=N.new('ShaderNodeMath');mult.operation='MULTIPLY';mult.inputs[1].default_value=strength;L.new(b.outputs['Color'],mult.inputs[0]);
   for p in pr:
    base=p.inputs['Base Color'];mix=N.new('ShaderNodeMixRGB');L.new(mult.outputs[0],mix.inputs[0]);L.new(t.outputs['Color'],mix.inputs[2])
    if base.is_linked:L.new(base.links[0].from_socket,mix.inputs[1])
    else:mix.inputs[1].default_value=base.default_value
    L.new(mix.outputs[0],base)
   m.materials.append(mat);mats[key]=len(m.materials)-1
  f.material_index=mats[key];mn,mx=d['uBounds'];zn,zx=d['zBounds'];x,y,w,h=d['atlasRect'];Udir=np.asarray(d['horizontal']);
  for li in f.loop_indices:
   pos=V[m.loops[li].vertex_index];uv.data[li].uv=(x+w*(pos@Udir-mn)/(mx-mn),y+h*(pos[2]-zn)/(zx-zn))
  count+=1
 assert count>0 and before==digest();return dict(physicalFaces=count,supportedTexels=D['supportedTexels'],materialCopies=len(mats),geometryChanged=False,limits=D['limits'])
