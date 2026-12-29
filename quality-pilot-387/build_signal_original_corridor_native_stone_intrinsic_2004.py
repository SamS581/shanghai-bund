"""Reversible source intrinsic stone material candidate, same geometry and
physical joint/stone shader, replace only the native tile albedo/mask nodes."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 records=[]
 for reg in ('fourth','fifth','sixth'):
  D=json.load(open(R/f'original-corridor-{reg}-native-deck-tile-metrics-private.json'))
  for q in D['tiles']:
   i=q['index'];m=bpy.data.materials.get(f'2004 {reg} native observed stone tile {i}');assert m and m.use_nodes
   N,L=m.node_tree.nodes,m.node_tree.links;stem=f'original-corridor-{reg}-native-tile-{i}'
   changed=0
   for n in N:
    if n.type!='TEX_IMAGE' or not n.image:continue
    name=n.image.name
    if stem+'-atlas' in name:f=stem+'-intrinsic-private.jpg'
    elif stem+'-mask' in name:f=stem+'-intrinsic-mask-private.png'
    else:continue
    n.image=bpy.data.images.load(str(R/f),check_existing=True);n.image.pack();changed+=1
    if 'mask' in f:
     n.image.colorspace_settings.name='Non-Color'
     for link in list(n.outputs['Color'].links):
      to=link.to_node
      if to.type=='MATH' and to.operation=='MULTIPLY' and not to.inputs[1].is_linked:
       to.inputs[1].default_value=.55
   assert changed==2, (reg,i,changed)
   records.append(dict(region=reg,tile=i,albedoAndMaskReplaced=True))
 return dict(tiles=len(records),materialRecords=records,limits='Source detail and mild dark bands retained, broad color/shadow variation suppressed, reduced texture blend on prior physically shaded slabs. Not an independently recovered reflectance map.')
