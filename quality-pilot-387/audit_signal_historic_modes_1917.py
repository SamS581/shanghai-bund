"""Independent saved-scene audit of the selected historic structure and two tree transforms."""
import bpy,numpy as np,hashlib,json,sys
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-historic-mode-sync-1912';O.mkdir(exist_ok=True);mode=sys.argv[-1]
bpy.context.view_layer.update();s=bpy.context.scene
names=[x.name for x in s.objects if x.name=='1757 Huarong photograph constrained structure' or x.name.startswith('1901 ') or x.name.startswith('1909 native photo-constrained')]
r=json.load(open(J/'signal-historic-occlusion-render-1905/tree-render-public.json'));trees=[q['object']for q in r['transforms']]
def h(ob):
 m=ob.data;v=np.asarray([tuple(x.co)for x in m.vertices],dtype='<f4');f=np.asarray([i for p in m.polygons for i in p.vertices],dtype='<i4')
 world=np.asarray([tuple(ob.matrix_world@x.co)for x in m.vertices],dtype='<f4')
 return {'geometrySHA256':hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest(),'worldSHA256':hashlib.sha256(world.tobytes()+f.tobytes()).hexdigest(),'transformSHA256':hashlib.sha256(np.asarray(ob.matrix_world,dtype='<f4').tobytes()).hexdigest(),'faces':len(m.polygons)}
rep={'mode':mode,'objects':{n:h(s.objects[n])for n in names},'trees':{n:h(s.objects[n])for n in trees},'count':len(names)+len(trees)}
(O/f'{mode}-independent-hashes-public.json').write_text(json.dumps(rep,indent=2));print(mode,rep['count'])
