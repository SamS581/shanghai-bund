"""Reversible texture refinement on actual visible preexisting mapped north
faces. Geometry unchanged. Only triangulated/label-gated training atlas
support blends with the earlier materials."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 F=json.load(open(R/'original-corridor-third-north-visible-faces-private.json'));M=json.load(open(R/'original-corridor-third-north-visible-face-atlas-metrics-private.json'));used=[];skipped=[]
 for m0 in M:
  idx=m0['index'];f=F[idx];o=bpy.data.objects.get(f['object'])
  if o is None or o.type!='MESH' or f['face']>=len(o.data.polygons):skipped.append(idx);continue
  mesh=o.data;po=mesh.polygons[f['face']];now=np.array([list(o.matrix_world@mesh.vertices[i].co)for i in po.vertices])
  if now.shape!=(4,3) or np.max(abs(now-np.asarray(f['vertices'])))>.02:skipped.append(idx);continue
  old=mesh.materials[po.material_index]
  if not old or not old.use_nodes or not any(n.type=='BSDF_PRINCIPLED' for n in old.node_tree.nodes):skipped.append(idx);continue
  uvName='2004 local north visible source uv';previous=mesh.uv_layers.active;uv=mesh.uv_layers.get(uvName) or mesh.uv_layers.new(name=uvName)
  for i,u in zip(po.loop_indices,((0,0),(1,0),(1,1),(0,1))):uv.data[i].uv=u
  mat=old.copy();mat.name=f'2004 local north visible source material {idx}';N,L=mat.node_tree.nodes,mat.node_tree.links;p=next(x for x in N if x.type=='BSDF_PRINCIPLED');U=N.new('ShaderNodeUVMap');U.uv_map=uv.name
  def image(suffix,noncolor=False):
   T=N.new('ShaderNodeTexImage');T.image=bpy.data.images.load(str(R/f'original-corridor-third-north-visible-face-{idx}-{suffix}'),check_existing=True)
   if noncolor:T.image.colorspace_settings.name='Non-Color'
   T.image.pack();T.extension='CLIP';L.new(U.outputs[0],T.inputs['Vector']);return T
  T=image('atlas-private.jpg');mask=image('mask-private.png',True);fac=N.new('ShaderNodeMath');fac.operation='MULTIPLY';fac.inputs[1].default_value=.83;L.new(mask.outputs[0],fac.inputs[0])
  for key,gain in [('Base Color',1.35),('Emission Color',.65)]:
   inp=p.inputs[key];oldlink=inp.links[0].from_socket if inp.is_linked else None;color=inp.default_value[:];mix=N.new('ShaderNodeMixRGB');L.new(fac.outputs[0],mix.inputs[0]);g=N.new('ShaderNodeVectorMath');g.operation='SCALE';g.inputs['Scale'].default_value=gain;L.new(T.outputs[0],g.inputs[0]);L.new(g.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],inp)
   if oldlink:L.new(oldlink,mix.inputs[1])
   else:mix.inputs[1].default_value=color
  if previous is not None:mesh.uv_layers.active=previous
  mesh.materials.append(mat);po.material_index=len(mesh.materials)-1;used.append(idx)
 bpy.context.view_layer.update();return dict(applied=len(used),skipped=len(skipped),atlasTexels=sum(x['texels']for x in M if x['index']in used),geometryChanged=False,limits='Existing mapped face textures; source alignment and independent appearance still require actual rendered validation.')
