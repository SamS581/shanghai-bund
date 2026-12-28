"""Reopened physical streetlight geometry fingerprint and actual mode lamps."""
import bpy,numpy as np,hashlib,json,sys
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];s=bpy.context.scene;prefix='2004 source-confirmed streetlight ';objects=sorted((o for o in s.objects if o.name.startswith(prefix)and o.type=='MESH'),key=lambda o:o.name);assert len(objects)==26
res={}
for o in objects:
 m=o.data;v=np.array([tuple(o.matrix_world@x.co)for x in m.vertices],dtype='<f4');l=np.array([x.vertex_index for x in m.loops],dtype='<i4');mi=np.array([x.material_index for x in m.polygons],dtype='<i4');res[o.name]={'vertices':len(v),'faces':len(m.polygons),'meshWorldSHA256':hashlib.sha256(v.tobytes()+l.tobytes()+mi.tobytes()).hexdigest(),'visible':not o.hide_render}
lights=[o for o in s.objects if o.type=='LIGHT'and o.name.startswith(prefix)];assert len(lights)==(2 if mode=='night'else 0)
r={'mode':mode,'geometry':res,'modeledLocalLightEnergies':sorted(float(x.data.energy)for x in lights)};(R/f'northern-road-lamp-{mode}-geometry-public.json').write_text(json.dumps(r,indent=2));print(mode,'meshCount',len(res),'lights',r['modeledLocalLightEnergies'],flush=True)
