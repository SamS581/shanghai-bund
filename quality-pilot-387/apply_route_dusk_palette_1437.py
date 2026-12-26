"""Optional actual-swatch calibrated dusk-only physical route palette.
Keep 1414 measured grid, stripes and source relative stone variation.
No day/night change. Disabled baseline exact; never fit whole reserves.
Each color requires range support and three independently validated
configured dusk swatch responses before use.
"""
import bpy,json,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/route-native-joints-1399';D=json.load(open(p/'dusk-swatch-1436/candidate-dusk-palette-1436-public.json'));assert D['allThreeIndependentSwatchFitsQualified'];rows=[]
for q in D['tiles']:
 if any(q[k]['outsideSwatchRangeRGBChannels'] for k in ('light','dark')):continue
 ma=bpy.data.materials.get('physically tiled paving '+q['tile'])
 if not ma or not ma.use_nodes:continue
 pal=ma.node_tree.nodes.get('1407 physical light dark palette')
 if pal:rows.append((pal,q))
assert len(rows)>=8,len(rows)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m)
 if m=='dusk' and os.getenv('BUND_ROUTE_DUSK_PALETTE','0')=='1' and os.getenv('BUND_ROUTE_PAVING_VARIANT','off')!='off':
  for pal,q in rows:
   pal.inputs[1].default_value=(*q['light']['candidateLinearAlbedo'],1.)
   pal.inputs[2].default_value=(*q['dark']['candidateLinearAlbedo'],1.)
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-dusk-palette-1437-public.json').write_text(json.dumps({'paletteTiles':len(rows),'qualifiedLocalPaletteTiles':sum(q['sourceLocalPaletteQualified'] for _,q in rows),'limits':'Dusk-only calibrated physical palette candidate; source radiance not absolute BRDF. Actual source appearance reserves and novel walking validation required.'},indent=2));print('1437 dusk-mode palette candidate',len(rows),flush=True)
