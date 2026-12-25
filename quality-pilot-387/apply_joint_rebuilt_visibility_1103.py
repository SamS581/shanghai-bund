"""Exact 463 source visibility for changed joint north envelopes. Compose
with 1099 exact semantic alpha gate; old packed sources are preserved, only
corrected ID/depth pixels substituted in dusk. No projected sky/lamps."""
import bpy,json,re
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/joint-bank-1091/updated-visibility-1100';g=bpy.data.node_groups['403 exact source visibility north-dusk-463'];rows=[]
for n in g.nodes:
 if n.type!='TEX_IMAGE' or not n.image:continue
 m=re.fullmatch(r'north-city-(\d+)-(depth|id)\.png',n.image.name)
 if not m:continue
 new=bpy.data.images.load(str(p/f'north-city-{m[1]}-1100-{m[2]}.png'),check_existing=True);new.colorspace_settings.name='Non-Color';rows.append((n,n.image,new))
assert len(rows)==12,len(rows)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for n,old,new in rows:n.image=new if mode=='dusk' else old
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1103-public.json').write_text(json.dumps({'replacedDepthIdTextures':len(rows),'mode':'dusk jointly corrected geometry+semantic sources','limits':'Old packed maps restored in other modes. Source visibility subset and exact modeled IDs, not measured geometry. Actual compare required.'},indent=2));print('1103 depth/identity source visibility',len(rows),flush=True)
