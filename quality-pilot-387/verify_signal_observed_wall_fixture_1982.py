"""Re-open and audit actual selected scenic fixture and its modeled base."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene
objects=[o for o in s.objects if o.name.startswith('1982 ')];assert len(objects)>=13 and all(not o.hide_render for o in objects)
D=json.load(open(O/'wall-fixture-geometry-private.json'));W=json.load(open(O/'stairwell-actual-display-wall-geometry-private.json'));base=np.array(D['worldPoints'][0]);u=D['baseWallU'];base[1]=W['leftTop']+(W['rightTop']-W['leftTop'])*(u-W['leftU'])/(W['rightU']-W['leftU'])+.012;U=np.array(W['horizontalAxis'])
v=base+U*.18+np.array([0,.18,0]);start=Vector((v[0],-v[2],v[1]));deps=bpy.context.evaluated_depsgraph_get();h,loc,no,ix,o,ma=s.ray_cast(deps,start,Vector((0,0,-1)),distance=.6);assert h and o.name.startswith('1982 ')and loc.z>base[1]-.2
def sig(o):
 p=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='<f4');f=np.array([i for q in o.data.polygons for i in (*q.vertices,-1)],dtype='<i4');return hashlib.sha256(p.tobytes()+f.tobytes()).hexdigest()
p={'meshHashes':{o.name:sig(o)for o in objects if o.type=='MESH'},'visibleSceneObjects':len(objects),'fixtureSupport':o.name,'supportHeightDifferenceM':float(loc.z-base[1])}
(O/'wall-fixture-reopen-public.json').write_text(json.dumps(p,indent=2));print('FIXTURE REOPEN VERIFIED',len(objects),o.name,flush=True)
