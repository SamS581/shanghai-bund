"""Hash selected physical visual geometry and actual transform arrays independent of render mode."""
from pathlib import Path
import bpy,numpy as np,json,hashlib,sys
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-forward-context-modes-1894';O.mkdir(exist_ok=True);mode=sys.argv[-1];assert mode in ('dusk','day','night')
bpy.context.view_layer.update();s=bpy.context.scene;rep={}
cache={}
for ob in s.objects:
 n=ob.name
 if not (n=='1876 fixed forward waterfront scene' or n.startswith('1884 roadside ') or n.startswith('1890 near roadside ') or n.startswith('1893 ') and n.endswith('depth scenic mass')):continue
 m=ob.data
 if m.name not in cache:
  v=np.asarray([tuple(q.co)for q in m.vertices],dtype='<f4');f=np.asarray([j for p in m.polygons for j in p.vertices],dtype='<i4');cache[m.name]=hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
 rep[n]={'geometrySHA256':cache[m.name],'transformSHA256':hashlib.sha256(np.asarray(ob.matrix_world,dtype='<f4').tobytes()).hexdigest(),'faces':len(m.polygons)}
old=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];v=np.asarray([tuple(p.co)for p in old.data.vertices],dtype='<f4');f=np.asarray([j for p in old.data.polygons for j in p.vertices],dtype='<i4')
r={'mode':mode,'oldGuardGeometrySHA256':hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest(),'oldGuardFaces':len(old.data.polygons),'objects':rep}
(O/f'{mode}-actual-hash-public.json').write_text(json.dumps(r,indent=2));print(mode,len(rep),len(old.data.polygons))
