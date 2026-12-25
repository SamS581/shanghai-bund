"""Optional two-volume north context candidate, validated against three
frozen source geometry masks (1065). Preserve exact original object and
non-dusk modes; same existing physical source material on candidate.
Actual full-scene check required because legacy appearance proxies may
still disagree with the solid geometry."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/geometry-audit-1061'
r=json.load(open(p/'podium-tower-1062-public.json'));G=json.load(open(p/'podium-tower-1062-geometry-private.json'))
old=bpy.data.objects[r['object']];ma=old.data.materials[0];assert ma
objects=[]
faces=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
for name in ['podium','tower']:
 V=np.asarray(G[name]);m=bpy.data.meshes.new('1066 north aligned '+name);m.from_pydata((V[:,[0,2,1]]*[1,-1,1]).tolist(),[],faces);m.update();o=bpy.data.objects.new('1066 north aligned '+name,m);bpy.context.collection.objects.link(o);m.materials.append(ma);o['1066 source candidate']=True;objects.append(o)
prev=bpy.app.driver_namespace['apply_selected_923'];oldHidden=old.hide_render
def mode(mode):
 prev(mode);enabled=mode=='dusk';old.hide_render=True if enabled else oldHidden
 for o in objects:o.hide_render=not enabled
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'podium-tower-1066-scene-public.json').write_text(json.dumps({'replacedObject':old.name,'candidateObjects':[o.name for o in objects],'material':ma.name,'mode':'dusk only','limits':'Mapped footprint subset and training geometry fit, independent reserved geometry diagnostic passed. Actual rendering and appearance not yet selected.'},indent=2));print('1066 podium tower candidate',old.name,flush=True)
