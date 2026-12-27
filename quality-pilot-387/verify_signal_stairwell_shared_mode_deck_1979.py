"""Reopen saved day/night shared physical candidate, confirm 17 exact
new meshes, original lower ground and all 96 deck support samples."""
import bpy,sys,json,numpy as np,hashlib
from pathlib import Path
from mathutils import Vector
mode=sys.argv[-1];assert mode in ['day','night'];O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;cam=s.camera;D=np.load(O/'stairwell-local-platform-private.npz');c=D['origin'];axis=D['along'];norm=D['normal'];fit=D['fit']
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(u,v,y):
 p=c+u*axis+v*norm;p[1]=y;return p
def g(u,v):return fit[0]+fit[1]*u+fit[2]*v
q=json.load(open(O/f'stairwell-{mode}-shared-deck-walk-public.json'))
def meshhash(ob):
 P=np.array([ob.matrix_world@v.co for v in ob.data.vertices],dtype='<f4');idx=np.array([l.vertex_index for l in ob.data.loops],dtype='<i4');return hashlib.sha256(P.tobytes()+idx.tobytes()).hexdigest()
assert all(meshhash(bpy.data.objects[n])==h for n,h in q['geometryHashes'].items())
ds=bpy.context.evaluated_depsgraph_get();heights=[]
for v in [.32,1.1,2.3,3.15]:
 for u in np.linspace(-2.7,3,24):
  hh=g(u,v);p=w(xyz(u,v,hh+2.2));d=Vector((0,0,-1));Z=None
  for i in range(32):
   hit,loc,normal,ind,ob,ma=s.ray_cast(ds,p,d,distance=6)
   if not hit:break
   if ob.name=='1978 complete measured side platform floor' and normal.z>.7:Z=loc.z;break
   p=loc+d*.005
  if Z is not None:heights.append(abs(Z-hh))
assert len(heights)==96 and max(heights)<.025
images=[im for im in bpy.data.images if 'stairwell-shared-mode-inferred-'in im.name];assert len(images)==2 and all(i.packed_file for i in images)
r={'mode':mode,'validDeckPoints':len(heights),'maxDeckHeightResidualM':float(max(heights)),'newMeshHashesMatch':len(q['geometryHashes']),'packedRelightableImages':[i.name for i in images]}
(O/f'stairwell-{mode}-shared-deck-reopen-public.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
# actual same saved eye-level scene
h=next(v['ground']for v in q['walks']if v['index']==0 and v['variant']=='current');C=xyz(-1.55,1.4,h+1.65);direction=-norm*.48+axis*.88;direction[1]=-.15
cam.location=w(C);cam.rotation_euler=w(direction).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=25;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;s.render.pixel_aspect_x=s.render.pixel_aspect_y=1;s.render.use_border=s.render.use_crop_to_border=False
s.cycles.samples=20;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
bpy.context.view_layer.update();s.render.filepath=str(O/f'stairwell-{mode}-shared-deck-reopened-private.png');bpy.ops.render.render(write_still=True)
