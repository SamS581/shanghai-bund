"""Optional mode-specific physical diffuse normalization, after selected
dusk material and effective virtual lamps. Preserve light chroma, stripe
geometry, and exact other-mode behavior."""
import bpy,json,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/route-native-joints-1399/dusk-material-light-fit-1440/response-1459';D=json.load(open(p/'normalization-1465-public.json'));rows=[]
for q in D['tiles']:
 m=bpy.data.materials.get('physically tiled paving '+q['tile'])
 if m and m.use_nodes:
  n=m.node_tree.nodes.get('1407 physical light dark palette')
  if n:rows.append((n,q))
assert len(rows)>=12;prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m)
 if m=='dusk' and os.getenv('BUND_NORMALIZED_DUSK_LAMPS_1465','0')=='1':
  for n,q in rows:n.inputs[1].default_value=(*q['lightLinearColor'],1.);n.inputs[2].default_value=(*q['darkLinearColor'],1.)
bpy.app.driver_namespace['apply_selected_923']=mode
