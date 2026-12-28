"""Higher-sample actual physical night render at geographically initialized reference camera.
Mapillary axis-angle orientation used as a prior only; unknown focal and
camera offset preclude quantitative same-camera photometry."""
import bpy,numpy as np,json,math,sys
from mathutils import Vector,Matrix
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'local-canopy-calibrated-private.npz');s=bpy.context.scene;cam=s.camera;deps=bpy.context.evaluated_depsgraph_get()
D=json.loads((R/'nearby-night-geographic-priors-private.json').read_text())['anchors'];i=int(sys.argv[-2]);variant=sys.argv[-1];fit=json.loads((R/'nearby-night-optics-fit-private.json').read_text());f=float(fit['focalMm']);a=D[i];x,z=a['priorLocalXZ'];dy=Q['C'][a['nearestDuskIndex'],1];p=Vector((x,-z,dy+3));support=None
for j in range(40):
 hit,l,n,ix,o,ma=s.ray_cast(deps,p,Vector((0,0,-1)),distance=13)
 if not hit:break
 if n.z>.65 and l.z<dy-.2 and any(k in o.name.lower() for k in ('paving','promenade','ground','terrain','floor','deck','stone','plaza','walk','upper path')):
  support=(l,o.name);break
 p=l+Vector((0,0,-.02))
if support is None: raise RuntimeError('No confirmed geographic ground support')
l,obj=support;cam.location=Vector((x,-z,l.z+1.65))
# Metadata Rodrigues rotation maps ENU to perspective-camera right/down/forward.
# World Blender axes already east/north/up, hence raw rotation rows are directions.
v=np.array(a['computedRotation']);angle=np.linalg.norm(v);axis=v/max(angle,1e-9);M=Matrix.Rotation(float(angle),3,Vector(axis));basis=np.asarray(M,dtype=float)
src=R.parent/'signal-day-night-source-audit-1689/acquired-lighting-private/api-acquisition-private.json'; rec=next(x for x in json.loads(src.read_text())['verified'] if x['file']==a['file']);m=rec['metadata'];delta=math.radians((m['computed_compass_angle']-m['compass_angle']+180)%360-180+8);turn=Matrix.Rotation(delta,3,'Z');vrel=np.asarray(fit['rotationVectorsRelativeTo14mmCompassedSource'].get(str(i),[0,0,0])); ar=float(np.linalg.norm(vrel));rel=Matrix.Rotation(ar,3,Vector(vrel/ar)) if ar>1e-9 else Matrix.Identity(3);old_basis=turn@M.transposed();nb=old_basis@rel.transposed();cam.rotation_euler=Matrix(np.column_stack([np.array(nb.col[0]),-np.array(nb.col[1]),-np.array(nb.col[2])])).to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=f;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=64;s.cycles.adaptive_threshold=.055;s.cycles.use_denoising=True;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.render.use_persistent_data=False;s.render.resolution_x=960;s.render.resolution_y=720;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
s.render.filepath=str(R/f'northern-night-highquality-{i}-{variant}-private.png');bpy.ops.render.render(write_still=True)
(R/f'northern-night-highquality-{i}-{variant}-private.json').write_text(json.dumps({'source':a['file'],'cameraXYZ':list(cam.location),'rotation':list(cam.rotation_euler),'lensMm':f,'ground':obj,'limits':'Geographic prior and distant-angular source fit, not calibrated photometry or exact pose.'},indent=2))
print('Night prior ground supported',obj,'eye height 1.65m',flush=True)
