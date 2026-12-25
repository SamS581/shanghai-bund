"""Diagnostic only: disable legacy northern source projection in dusk
while preserving existing geometry and day/night. Actual A/B will identify
whether giant baked lamps/warped architecture originate in this layer.
No new texture or claim that fallback is more realistic."""
import bpy,json
from pathlib import Path
p=Path('quality-pilot-387/endpoint-surface-1052')
rows=[]
for m in bpy.data.materials:
 if m.use_nodes:
  q=m.node_tree.nodes.get('Northern observed dusk toggle 463')
  if q:rows.append((m.name,q))
assert rows,'No actual 463 mode control in packed scene'
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 if mode=='dusk':
  for _,q in rows:q.outputs[0].default_value=0.
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'north-dusk-projection-1074-public.json').write_text(json.dumps({'actualModeControls':[k for k,_ in rows],'diagnosticMode':'dusk only','limits':'Legacy northern projection disabled, fallback authored physical material only. Actual full-scene comparison required; do not select merely for removing one artifact.'},indent=2));print('1074 controls',len(rows),flush=True)
