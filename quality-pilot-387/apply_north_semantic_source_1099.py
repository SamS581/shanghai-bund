"""Exact source semantic alpha gate on active north building projector;
all six source colors and existing depth/ID checks preserved. Use only in
experimental dusk variant, compare same joint geometry with/without gate."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-projector-1090/semantic-clean-1098';g=bpy.data.node_groups['403 exact source visibility north-dusk-463'];rows=[]
for n in g.nodes:
 if n.type!='TEX_IMAGE' or not n.image:continue
 name=n.image.name
 if name.startswith('north-city-') and name.endswith('.png') and '-depth' not in name and '-id' not in name:
  i=int(name.split('-')[2].split('.')[0]);new=bpy.data.images.load(str(p/f'north-city-{i}-1098-rgba-private.png'),check_existing=True);rows.append((n,n.image,new))
assert len(rows)==6
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for n,old,new in rows:n.image=new if mode=='dusk' else old
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1099-public.json').write_text(json.dumps({'activeGroup':g.name,'sourceImages':len(rows),'exactSemanticBuildingAlphaOnly':True,'mode':'dusk candidate','limits':'Existing source depth and object identity gating retained. Alpha gate is independent of heldout images; source building labels imperfect. Actual comparison pending.'},indent=2));print('1099 active semantic source gate',len(rows),flush=True)
