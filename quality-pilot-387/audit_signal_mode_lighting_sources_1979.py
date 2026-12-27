"""Read selected scene lighting settings and export only named local
day/night west-side reference images, for illumination analysis privately."""
import bpy,json,sys,re
from pathlib import Path
mode=sys.argv[-1];J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';folder=O/f'local-{mode}-illumination-sources-private';folder.mkdir(exist_ok=True);s=bpy.context.scene
ref=[]
for im in bpy.data.images:
 n=im.name.lower()
 if im.packed_file and any(k in n for k in [f'owner-west-{mode}',f'{mode}-public-reference',f'{mode}-native',f'{mode}-north-color']):
  name=re.sub(r'[^A-Za-z0-9_.-]','_',im.name);p=folder/name;p.write_bytes(im.packed_file.data);ref.append({'name':name,'size':list(im.size),'bytes':p.stat().st_size})
light=[]
for o in s.objects:
 if o.type=='LIGHT'and not o.hide_render:
  L=o.data;P=o.matrix_world.translation
  if abs(P.x-216)<100 and abs(P.y+542)<100:
   light.append({'name':o.name,'type':L.type,'energy':L.energy,'color':list(L.color),'world':list(P)})
world=[]
if s.world and s.world.use_nodes:
 for n in s.world.node_tree.nodes:
  if n.type=='BACKGROUND':world.append({'type':n.type,'strength':n.inputs['Strength'].default_value,'color':list(n.inputs['Color'].default_value),'linked':n.inputs['Color'].is_linked})
view=s.view_settings;rep={'mode':mode,'nearLights':light,'world':world,'viewTransform':view.view_transform,'look':view.look,'exposure':view.exposure,'gamma':view.gamma,'imageRefs':ref,'limits':'Existing mode reference data and model illumination settings; photo derivatives retained privately.'}
(O/f'local-{mode}-illumination-audit-public.json').write_text(json.dumps(rep,indent=2));print(mode,len(ref),'near lights',len(light),'world',world,'exposure',view.exposure,flush=True)
