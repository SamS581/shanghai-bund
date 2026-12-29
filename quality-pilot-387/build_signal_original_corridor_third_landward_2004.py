"""Regional original-capture landward extension: training projection-backed
pavement, source-supported hedge alignment, approximate foliage and stone/
timber benches. Preserve global scenes and previous refined regional base."""
import bpy,numpy as np,json,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
M=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_original_corridor_refined_deck_2004.py'));mesh=M['mesh'];material=M['material']
def build(photo_gain=1.0):
 D=json.load(open(R/'original-corridor-third-landward-extension-private.json'));V=np.asarray(D['vertices']);F=[list(reversed(f)) for f in D['faces']]
 original=bpy.data.materials.get('2004 third corridor corridor observed physical deck');assert original is not None
 mat=original.copy();mat.name='2004 third corridor source-supported landward extension stone';nodes=mat.node_tree.nodes
 for node in nodes:
  if node.type=='MATH' and node.operation=='MULTIPLY' and not node.inputs[1].is_linked and abs(node.inputs[1].default_value-.78)<1e-4:node.inputs[1].default_value*=photo_gain
 for n in nodes:
  if n.type=='TEX_IMAGE' and n.image:
   if 'original-corridor-third-refined-deck-source-atlas' in n.image.name:
    n.image=bpy.data.images.load(str(R/'original-corridor-third-landward-extension-source-atlas-private.jpg'),check_existing=True);n.image.pack()
   elif 'original-corridor-third-refined-deck-source-mask' in n.image.name:
    n.image=bpy.data.images.load(str(R/'original-corridor-third-landward-extension-source-mask-private.png'),check_existing=True);n.image.colorspace_settings.name='Non-Color';n.image.pack()
 o=mesh('2004 third corridor regional landward extension paving',V,F,mat)
 for name,co in [('original corridor native source atlas',D['uv']),('1811 slab metric coordinates',D['metricUV']),('continuous physical wall coordinates',D['uv'])]:
  uv=o.data.uv_layers.new(name=name);a=np.asarray(co,np.float32);uv.data.foreach_set('uv',a[[l.vertex_index for l in o.data.loops]].ravel())

 bpy.context.view_layer.update()
 return dict(extensionObservedAreaM2=D['supportedAreaM2'],extensionCoverage=D['supportedFraction'],limits='3-view corroborated native ground appearance on a locally fitted slope; holes masked. No claim of complete surveyed plaza.')
