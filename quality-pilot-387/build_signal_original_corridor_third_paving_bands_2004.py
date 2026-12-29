"""Replace only the source atlas color with the fitted-band candidate on
actual physical deck meshes. Existing geometry, masks and slab relief
unchanged. Keep source unsupported locations masked."""
import bpy,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(include_landward=False):
 count=0
 for stem,name in [('refined-deck','2004 third corridor corridor observed physical deck'),('landward-extension','2004 third corridor source-supported landward extension stone')]:
  if stem=='landward-extension' and not include_landward:continue
  m=bpy.data.materials.get(name);assert m
  for n in m.node_tree.nodes:
   if n.type=='TEX_IMAGE' and n.image and f'original-corridor-third-{stem}-source-atlas' in n.image.name:
    n.image=bpy.data.images.load(str(R/f'original-corridor-third-{stem}-fitted-bands-atlas-private.jpg'),check_existing=True);n.image.pack();count+=1
 assert count==(2 if include_landward else 1),count
 return dict(sourceFit=json.load(open(R/'original-corridor-third-paving-fitted-bands-private.json'))['metrics'],textureSurfaces=count,geometryUnchanged=True,limits='Physical band material trial; only whole-photo actual comparison establishes benefit.')
