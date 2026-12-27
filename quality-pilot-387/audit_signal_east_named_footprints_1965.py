import bpy,json
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958'
out={}
for name in ['solid east context 164970992','solid east context 448242492','solid east context 520990202','solid east context 281583582']:
 o=bpy.data.objects.get(name)
 if not o:continue
 verts=[list(o.matrix_world@v.co)for v in o.data.vertices];out[name]={'verticesWorldBlender':verts,'polygonCount':len(o.data.polygons),'materialNames':[m.name for m in o.data.materials if m]}
(O/'east-named-footprints-public.json').write_text(json.dumps(out,indent=2));print({k:(len(v['verticesWorldBlender']),v['polygonCount'])for k,v in out.items()})
