"""Export exact compact city triangles in calibrated source-camera coordinates,
for perspective-correct depth gating of source texture. No geometry edits."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-skyline-projection-1672';O.mkdir(exist_ok=True)
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));delta=np.array(cfg['targetXYZ'])-np.array(cfg['actualWalkingHeightCameraXYZ'])
f=delta/np.linalg.norm(delta);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
def B(x):return np.array((x[0],-x[2],x[1]))
basis=np.stack([B(r),B(u),B(f)],axis=1);c=B(C[65])
cf=bpy.data.collections['1667 mapped far bank scenic geometry'];obs=[o for o in cf.objects if o.type=='MESH' and o.name not in ('mapped far east land actual bank','actual far east retaining shoreline','actual far east bank walk strip')]
obs.append(bpy.data.objects['1651 mapped city proxy context']);tris=[]
for o in obs:
    me=o.data;me.calc_loop_triangles()
    v=np.array([tuple(o.matrix_world@q.co)for q in me.vertices],dtype=float);Q=(v-c)@basis
    faces=np.array([tuple(t.vertices)for t in me.loop_triangles]);a=Q[faces];good=(a[:,:,2].min(1)>30)
    if o.name=='1651 mapped city proxy context':good &= (v[faces].mean(1)[:,0]>400)
    a=a[good];tris.append(a.astype('<f4'))
a=np.concatenate(tris);a.tofile(O/'source65-city-camera-triangles-private.f32')
rep={'sourceCamera':65,'selectedCityObjects':len(obs),'exportedVisibleSideCandidateTriangles':len(a),'cameraWorldBlender':c.tolist(),'cameraBasisBlender':basis.tolist(),'width':1800,'height':1200,'focalPixels':1200,'limits':'Exact 3D model depth only, approximate map city geometry remains. Source photo does not determine depth; visibility gate rejects farther mapped surfaces.'}
(O/'skyline-depth-export-public.json').write_text(json.dumps(rep,indent=2));print(rep)
