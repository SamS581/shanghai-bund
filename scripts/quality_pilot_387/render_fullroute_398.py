"""Actual independent geographically distributed walking-eye renders. Each
day anchor is a distinct fixed world-depth object selected for the station,
not a seamless transition claim. Physical route, foliage, people and water
shared in all variants. Uncovered distant context uses mapped backing."""
import bpy,numpy as np,json,sys,math,time
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
root=Path.cwd();out=root/'quality-pilot-387'
# Existing physically shaded lighting and camera definitions.
prefix=(out/'render_benchmark.py').read_text().split('scene.render.use_persistent_data=True')[0];exec(compile(prefix,'benchmark_shared','exec'))
# Raw projected west radiance exhibited a visible off-building edge. Restore
# the physically shaded native facade node rather than silently select it.
for mat in bpy.data.materials:
 if not mat.name.startswith('landmark ') or not mat.use_nodes:continue
 n=mat.node_tree.nodes;l=mat.node_tree.links;output=next((q for q in n if q.type=='OUTPUT_MATERIAL'),None)
 if output and output.inputs['Surface'].is_linked:
  mix=output.inputs['Surface'].links[0].from_node
  if mix.type=='MIX_SHADER' and mix.inputs[2].is_linked and mix.inputs[2].links[0].from_node.type=='EMISSION' and mix.inputs[1].is_linked:
   l.new(mix.inputs[1].links[0].from_socket,output.inputs['Surface'])
path=sorted([(q[2],q[0]) for q in m['splat']['routePointsM']]);zz=np.array([q[0] for q in path]);xx=np.array([q[1] for q in path])
def eye(z,heading,lateral=0):
 x=float(np.interp(z,zz,xx))+lateral;a,b,c=m['pavement']['planeYXZ'];y=a*x+b*z+c
 for q in m['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=float(np.clip((z-lo)/(hi-lo),0,1));t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 P=Vector((x,y+1.65,z));q=cases[heading];R=Quaternion(q['quatWXYZ']).to_matrix();cam.location=C@P;cam.rotation_euler=(C@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.clip_end=5000;return list(P)
# Create fixed source-specific far meshes. No duplicate overlapping layers.
configs={
 'day-north':('native-day-north-397/day-north-mesh.npz','native-day-north-397/day-north-color.png','assets/day/gps-calibration-392.json',0),
 'day-south':('native-day-structural/day-2-mesh.npz','native-day-gps/day-2-color.png','assets/day/gps-calibration-392.json',2),
 'night':('native-night-396/night-mesh.npz','native-night-396/night-color.png','assets/night/physical-calibration-396.json',0)}
layers={}
def layer(key):
 if key in layers:return layers[key]
 meshFile,colorFile,calFile,idx=configs[key];q=np.load(out/meshFile);P=q['positions'];B=np.stack([P[:,0],-P[:,2],P[:,1]],-1);a=bpy.data.meshes.new(key+' fixed skyline geometry');a.from_pydata(B.tolist(),[],q['triangles'].tolist());a.update();o=bpy.data.objects.new(key+' fixed skyline geometry',a);bpy.context.collection.objects.link(o);ma=skyMat.copy();ma.name=key+' actual photographic radiance';tex=next(x for x in ma.node_tree.nodes if x.type=='TEX_IMAGE');tex.image=bpy.data.images.load(str(out/colorFile),check_existing=True);a.materials.append(ma);u=a.uv_layers.new(name='UVMap');inds=np.empty(len(a.loops),'i4');a.loops.foreach_get('vertex_index',inds);u.data.foreach_set('uv',q['uv'][inds].astype('f4').ravel());o.hide_render=True
 cal=next(x for x in json.load(open(out/calFile))['sources'] if x['sourceIndex']==idx);layers[key]=(o,cal);return layers[key]
# Ensure photographic cutoffs don't create an entirely empty distant city.
def context_visibility(cal):
 R=np.asarray(cal['rotationWorldToCamera']);p=np.asarray(cal['cameraWorldM']);f=cal['focalPxAt1200'];cx,cy=cal['principalAt1200'];H=cal['calibrationSize'][1]
 visible=0
 for o in bpy.data.objects:
  if not o.get('dusk_photosurface_replace'):continue
  points=np.asarray([(o.matrix_world@Vector(q))[:] for q in o.bound_box]);points=points[:,[0,2,1]];points[:,2]*=-1;pc=(points-p)@R.T;good=pc[:,2]>100
  if not good.any():o.hide_render=False;visible+=1;continue
  uv=pc[good,:2]/pc[good,2,None]*f+[cx,cy]
  # Outside actual source's horizontal support; backing only there.
  outside=uv[:,0].max()<-15 or uv[:,0].min()>1215
  o.hide_render=not outside;visible+=int(outside)
 return visible
def select(mode,z):
 lighting(mode)
 for o,cal in layers.values():o.hide_render=True
 skyobj.hide_render=(mode!='dusk')
 for o in bpy.data.objects:
  if o.name.startswith('fixed longitudinal city'):o.hide_render=(mode!='dusk')
 if mode=='dusk':return 'existing shared dusk fields',0
 key='night' if mode=='night' else ('day-north' if z<35 else 'day-south');o,cal=layer(key);o.hide_render=False
 return key,context_visibility(cal)
Q=[(-175,'east','day'),(-90,'west','dusk'),(30,'east','day'),(155,'north','dusk'),(-170,'east','night'),(245,'east','day')]
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [];Q=[Q[int(i)] for i in args] if args else Q
scene.render.use_persistent_data=True;scene.cycles.use_adaptive_sampling=True;scene.cycles.adaptive_threshold=.025;scene.cycles.use_denoising=False
reports=[]
for z,head,mode in Q:
 pos=eye(z,head);key,backing=select(mode,z)
 for o in bpy.data.objects:
  if o.name.startswith('synthetic visitor'):o.hide_render=False
 name=f'route398-{z}-{head}-{mode}-512.png';scene.render.resolution_x=scene.render.resolution_y=512;scene.render.resolution_percentage=100;scene.cycles.samples=20;scene.render.filepath=str(out/name);t=time.time();bpy.ops.render.render(write_still=True)
 assert (out/name).stat().st_size>10000;reports.append({'name':name,'zM':z,'heading':head,'mode':mode,'position':pos,'farLayer':key,'outsidePhotoBackingObjects':backing,'seconds':time.time()-t,'limits':'Discrete station-selected depth anchor; seamless transitions not proven.'});(out/'benchmark-route398-report.json').write_text(json.dumps(reports,indent=2));print(reports[-1],flush=True)
