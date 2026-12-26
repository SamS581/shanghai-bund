"""Swap source-supported blurred dusk textures for physically structured
source-informed fixed window cells; do not alter geometry, day, night, or
unobserved materials. Compare actual rendered silhouettes and appearance."""
import bpy,json,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-mapillary-1214/lot91-1227';d=p/'raffles-cell-radiance-1307';info=json.load(open(d/'atlas-1307-public.json'));rows={z['file']:z for z in info['rows']};sw=[]
for ma in bpy.data.materials:
 if not ma.use_nodes or not ma.name.startswith('1266 '):continue
 for n in ma.node_tree.nodes:
  if n.type!='TEX_IMAGE' or not n.image:continue
  original=n.image;file=Path(original.filepath).name
  if file not in rows or 'raffles-sharp-fallbacks-1266' not in original.filepath:continue
  tex=bpy.data.images.load(str(d/file),check_existing=True);sw.append((n,original,tex,file))
assert len(sw)>=6,len(sw)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);enable=m=='dusk' and os.getenv('BUND_RAFFLES_CELLS','1')=='1'
 for n,a,b,file in sw:n.image=b if enable else a
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1308-public.json').write_text(json.dumps({'materialLayers':len(sw),'sourceSupportedCells':info['sourceSupportedCells'],'mode':'dusk only','limits':'Same 3D shell and camera; original fixed radiance replaced only on source-supported traced window cells. Exact frame and window occupancy remain estimated. Other modes and unsupported surfaces unchanged.'},indent=2));print('1308 Raffles structured dusk material layers',len(sw),flush=True)
