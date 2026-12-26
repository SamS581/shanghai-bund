"""Optional extended source-derived daytime camera sky on existing verified
1326 world-aligned hook. All actual reserve diagnostics improved; physical
global illumination and water sky untouched. Actual browser/Blender
comparison must precede selection."""
import bpy,os,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/extended-native-sky-1375';r=json.load(open(p/'diagnostic-1377-public.json'));assert len(r['rows'])==3 and all(q['all fixed sky']['reductionPct']>0 for q in r['rows']);n=bpy.context.scene.world.node_tree.nodes;env=n['1326 observed native day cloud detail'];old=env.image;new=bpy.data.images.load(str(p/'extended-day-sky-1375.png'),check_existing=True);prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);env.image=new if m=='day' and os.environ.get('BUND_EXTENDED_DAY_SKY','0')=='1' else old
bpy.app.driver_namespace['apply_selected_923']=mode
print('1378 optional extended actual source day camera sky',new.size[:],flush=True)
