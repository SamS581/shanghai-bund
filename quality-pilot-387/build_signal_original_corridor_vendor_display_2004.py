"""Optional training-source photographic cabinet displays on inferred 3D
enclosures. Neither source branding nor photometric intensity is claimed.
Keep the earlier scene intact; apply locally to existing vendor geometry."""
import bpy
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(mode='dusk'):
 boxes=sorted([o for o in bpy.data.objects if o.name.startswith('2004 optional vendor glass front inset') and o.type=='MESH'],key=lambda o:o.name);assert len(boxes)==6
 diffusers=[o for o in bpy.data.objects if o.name.startswith('2004 optional vendor illuminated plain front') and o.type=='MESH'];assert len(diffusers)==6
 for o in diffusers:o.hide_render=True
 lights=sorted([o for o in bpy.data.objects if o.type=='LIGHT' and o.name.startswith('2004 vendor approximate soft display glow')],key=lambda o:o.name)
 for i,o in enumerate(lights):o.data.energy=(0 if mode=='day' else 6. if i<4 else 2.)
 for i,o in enumerate(boxes):
  name='serving' if i%2==0 else 'adjacent';im=bpy.data.images.load(str(R/f'original-corridor-vendor-display-{name}-private.png'),check_existing=True);im.pack()
  m=bpy.data.materials.new(f'2004 vendor rectified display {name} {i}');m.use_nodes=True;nt=m.node_tree;bs=nt.nodes.get('Principled BSDF');t=nt.nodes.new('ShaderNodeTexImage');t.image=im;t.extension='EXTEND';nt.links.new(t.outputs['Color'],bs.inputs['Base Color']);nt.links.new(t.outputs['Color'],bs.inputs['Emission Color']);bs.inputs['Emission Strength'].default_value=0 if mode=='day' else .42 if i<4 else .07;bs.inputs['Roughness'].default_value=.38
  o.data.materials.append(m);p=o.data.polygons[4];assert tuple(p.vertices)==(2,3,7,6);p.material_index=len(o.data.materials)-1
  uv=o.data.uv_layers.new(name='Source display UV')
  for l,v in zip(p.loop_indices,((1,0),(0,0),(0,1),(1,1))):uv.data[l].uv=v
 bpy.context.view_layer.update()
 return dict(mappedPanels=len(boxes),hiddenDiffusers=len(diffusers),displayLights=len(lights),material='Two person-free native training source patches, two inferred product cabinet styles; applied to six modeled front faces. Third location lower inferred emission. No original person or measured photometric intensity.')
