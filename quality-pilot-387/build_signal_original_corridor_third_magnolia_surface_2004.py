"""Reversible source-texture transfer onto existing mapped Magnolia faces,
without altering footprint or 320 m height. Existing material retained as
fallback where multiple actual training photographs do not agree."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(blend=.86):
 o=bpy.data.objects.get('solid north context 442978949');assert o and o.type=='MESH' and len(o.data.polygons)==13
 D=json.load(open(R/'original-corridor-third-magnolia-existing-faces-private.json'));metrics=json.load(open(R/'original-corridor-third-magnolia-surface-metrics-private.json'));m=o.data
 old=m.uv_layers.active;uv=m.uv_layers.new(name='2004 additional measured Magnolia photo face');fallback=[]
 for f in (10,11):
  poly=m.polygons[f];expected=np.array(D[f]['vertices']);now=np.array([list(o.matrix_world@m.vertices[i].co)for i in poly.vertices]);assert np.max(abs(expected-now))<.04
  for i,u in zip(poly.loop_indices,((0,0),(1,0),(1,1),(0,1))):uv.data[i].uv=u
  base=m.materials[poly.material_index];assert 'Magnolia' in base.name
  mat=base.copy();mat.name=f'2004 Magnolia additional training actual face {f}';N,L=mat.node_tree.nodes,mat.node_tree.links;p=next(n for n in N if n.type=='BSDF_PRINCIPLED');U=N.new('ShaderNodeUVMap');U.uv_map=uv.name;im=N.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(R/f'original-corridor-third-magnolia-face{f}-atlas-private.jpg'),check_existing=True);im.image.pack();im.extension='CLIP';L.new(U.outputs[0],im.inputs['Vector']);mask=N.new('ShaderNodeTexImage');mask.image=bpy.data.images.load(str(R/f'original-corridor-third-magnolia-face{f}-mask-private.png'),check_existing=True);mask.image.colorspace_settings.name='Non-Color';mask.image.pack();mask.extension='CLIP';L.new(U.outputs[0],mask.inputs['Vector'])
  fac=N.new('ShaderNodeMath');fac.operation='MULTIPLY';fac.inputs[1].default_value=blend;L.new(mask.outputs[0],fac.inputs[0])
  def mix_input(name,gain):
   inp=p.inputs[name];oldlink=inp.links[0].from_socket if inp.is_linked else None;value=inp.default_value[:];mix=N.new('ShaderNodeMixRGB');L.new(fac.outputs[0],mix.inputs[0])
   if oldlink:L.new(oldlink,mix.inputs[1])
   else:mix.inputs[1].default_value=value
   g=N.new('ShaderNodeVectorMath');g.operation='SCALE';g.inputs['Scale'].default_value=gain;L.new(im.outputs[0],g.inputs[0]);L.new(g.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],inp)
  mix_input('Base Color',1.35)
  mix_input('Emission Color',.70)
  m.materials.append(mat);poly.material_index=len(m.materials)-1;fallback.append(base.name)
 if old is not None:m.uv_layers.active=old
 bpy.context.view_layer.update();return dict(texture=metrics,physicalGeometryUnchanged=True,originalMaterialsRetained=fallback,limits='Training-only resampled photographed facade detail, no new geometry, dusk appearance candidate.')
