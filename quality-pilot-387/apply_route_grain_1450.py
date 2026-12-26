"""Optional actual source-scale light-granite grain candidate. Applies
only to measured joint/stripe branch, leaves all dark textures and other
modes intact. Reversible exact baseline. Source reserve qualification
does not imply full scene or real BRDF accuracy."""
import bpy,json,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/route-native-joints-1399/grain-spectrum-1448/candidate-1449';D=json.load(open(p/'grain-candidate-1449-public.json'));assert D['qualifiedLightTextureCandidate'];im=bpy.data.images.load(str(p/'light-relative-1449-private.png'),check_existing=True);im.colorspace_settings.name='Non-Color';rows=[]
for ma in bpy.data.materials:
 if not ma.use_nodes or not ma.name.startswith('physically tiled paving tile-'):continue
 q=ma.node_tree.nodes.get('1407 source-native light granite interiors')
 if q and q.image:rows.append((q,q.image))
assert len(rows)>=12,len(rows)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);on=m=='dusk' and os.getenv('BUND_ROUTE_GRAIN_1450','0')=='1'
 for q,old in rows:q.image=im if on else old
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1450-public.json').write_text(json.dumps({'lightTextureBindings':len(rows),'mode':'dusk','limits':'Optional light grain spectrum trial on 1437 measured geometry/lighting; color palette, dark textures and other modes remain unchanged.'},indent=2))
