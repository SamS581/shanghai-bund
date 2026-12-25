"""Exact active 463 group source-image alpha repair. The six retained RGB
images are byte-identical, only near-lamp alpha removed; existing depth and
ID gates remain unchanged. Reversible dusk-only candidate."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-projector-1090/lamp-clean-1094';g=bpy.data.node_groups['403 exact source visibility north-dusk-463'];rows=[]
for n in g.nodes:
 if n.type!='TEX_IMAGE' or not n.image:continue
 k=n.image.name
 if k.startswith('north-city-') and k.endswith('.png') and not any(x in k for x in ('-depth','-id')):
  i=int(k.split('-')[2].split('.')[0]);im=bpy.data.images.load(str(p/f'north-city-{i}-1094-rgba-private.png'),check_existing=True);rows.append((n,n.image,im))
assert len(rows)==6,len(rows)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for n,old,new in rows:n.image=new if mode=='dusk' else old
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1095-public.json').write_text(json.dumps({'activeNodeGroup':g.name,'sourceImages':len(rows),'onlyAlphaChanged':True,'geometryAndDepthIdGate':'unchanged','mode':'dusk','limits':'Targeted observed source masks, actual comparison required. Dormant old mesh not enabled.'},indent=2));print('1095 active source masks',len(rows),flush=True)
