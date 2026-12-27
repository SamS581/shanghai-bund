"""Reopen and verify optional static crowd scene placement, transform hash,
ground support and path clearance. It stays hidden by default."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;rows=json.load(open(O/'local-crowd-refined-placement-private.json'));group=bpy.data.collections['1984 optional local anonymous source-density visitors'];assert group.hide_render and len(group.objects)==len(rows)==50
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();supports=[]
for v in rows:
 o=s.objects[v['object']];assert o.instance_type=='COLLECTION'and o.instance_collection.name==v['asset'];assert hashlib.sha256(np.asarray(o.matrix_world,dtype='<f4').tobytes()).hexdigest()==v['matrixSHA256']
 x,z=v['worldXZ'];g=v['groundM'];h,l,n,ix,ob,ma=s.ray_cast(deps,Vector((x+.30,-z,g+.12)),Vector((0,0,-1)),distance=.35)
 assert h and abs(l.z-g)<.15,(v['object'],ob.name if h else '',l.z if h else None)
 supports.append(ob.name)
p=np.array([v['worldXZ']for v in rows]);d=np.linalg.norm(p[:,None]-p[None],axis=2);d[d<1e-7]=1e6
out={'defaultHidden':True,'verifiedTransforms':len(rows),'verifiedGroundRays':len(supports),'minimumActorSeparationM':float(d.min()),'uniqueAssetCollections':len(set(v['asset']for v in rows)),'minimumUpperCaptureSpineClearanceM':min(v['captureSpineDistanceM']for v in rows if v['zone']=='upper')}
(O/'local-crowd-refined-reopen-public.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
