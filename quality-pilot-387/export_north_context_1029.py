"""Export actual physical city mesh bounds and geometry in the northern
telephoto working volume. No changes, no inference from object names alone."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'north-context-1016'
hook=bpy.app.driver_namespace['apply_selected_923'];hook('dusk')
G=[];bpy.context.view_layer.update()
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or not o.name.startswith(('solid ','landmark ','873 ','887 ','921 ','868 ','894 ')):continue
 if not len(o.data.vertices):continue
 V=np.asarray([o.matrix_world@v.co for v in o.data.vertices],dtype='f4');P=np.c_[V[:,0],V[:,2],-V[:,1]]
 if P[:,0].max()<30 or P[:,0].min()>1000 or P[:,2].min()>-520 or P[:,2].max()<-1850 or P[:,1].max()<10 or len(P)>50000:continue
 G.append({'object':o.name,'V':P.tolist(),'F':[list(f.vertices) for f in o.data.polygons],'boundsM':[P.min(0).tolist(),P.max(0).tolist()],'materials':[ma.name if ma else '' for ma in o.data.materials]})
(d/'actual-north-context-1029-private.json').write_text(json.dumps(G,separators=(',',':')))
chosen=[x for x in G if any(id in x['object'] for id in ('293504473','446943992','446937834','446937836'))]
report={'actualMeshCount':len(G),'selectedArchTwinObjects':[{k:v for k,v in x.items() if k not in ('V','F')} for x in chosen],'limits':'Actual packed visible physical city geometry at dusk. Named mapped candidates only; not verified photoreal/identity or exact source occlusion.'};(d/'actual-north-context-1029-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
